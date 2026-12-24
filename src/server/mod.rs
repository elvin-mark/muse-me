//! Pure-Rust OpenAI-compatible HTTP/1.1 + SSE inference server.
//!
//! Exposes:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/completions`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming, text, multimodal `image_url`,
//!   Muse-Glimmer `reasoning_content` split, and ATEM `tool_calls`)

mod http;
mod openai;

use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::chat::tokenizer::ReasoningEffort;
use crate::core::error::Result;
use crate::core::json::json_quote;
use crate::model::{InferenceSession, MuseGlimmerModel};

struct PrefixCacheSlot {
    tokens: Vec<u32>,
    session: InferenceSession,
}

/// Thread-safe single-slot KV prefix cache for reusing system prompts and multi-turn chat KV
/// across consecutive HTTP requests.
pub(crate) struct PrefixCache {
    slot: Mutex<Option<PrefixCacheSlot>>,
}

impl PrefixCache {
    fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    pub(crate) fn checkout(
        &self,
        model: &MuseGlimmerModel,
        prompt_ids: &[u32],
        max_tokens: usize,
    ) -> (InferenceSession, usize) {
        let taken = self
            .slot
            .lock()
            .expect("prefix cache mutex poisoned")
            .take();
        let Some(mut entry) = taken else {
            // Start with a modest KV capacity and let `GpuKvCache`/`KvCache` grow on demand
            // so large `max_tokens` defaults (e.g. 4096..16384) don't eagerly OOM tight 24 GB GPUs.
            let init_cap = (prompt_ids.len() + max_tokens.min(512) + 16).min(4096);
            return (model.new_session(init_cap), 0);
        };

        let lcp = entry
            .tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();

        let reuse_len = if lcp == entry.tokens.len() && lcp == prompt_ids.len() && lcp > 0 {
            lcp
        } else {
            lcp.min(prompt_ids.len().saturating_sub(1))
        };

        let draft_feat_stride = model.drafter.as_ref().map_or(0, |d| {
            d.config.target_layer_ids.len() * model.config.text.hidden_size
        });

        if reuse_len > 0
            && entry.session.truncate_to(
                reuse_len,
                model.config.text.sliding_window,
                draft_feat_stride,
            )
        {
            return (entry.session, reuse_len);
        }

        entry.session.reset();
        (entry.session, 0)
    }

    pub(crate) fn checkin(
        &self,
        session: InferenceSession,
        prompt_ids: &[u32],
        gen_tokens: &[u32],
    ) {
        let kv_pos = session.kv.current_pos();
        let mut tokens = Vec::with_capacity(kv_pos);
        tokens.extend_from_slice(prompt_ids);
        tokens.extend_from_slice(gen_tokens);
        tokens.truncate(kv_pos);
        if tokens.len() == kv_pos && kv_pos > 0 {
            *self.slot.lock().expect("prefix cache mutex poisoned") =
                Some(PrefixCacheSlot { tokens, session });
        }
    }
}

/// Start the blocking OpenAI-compatible HTTP server on `host:port`.
pub fn serve(
    model: Arc<MuseGlimmerModel>,
    model_name: String,
    host: &str,
    port: u16,
    default_system_prompt: Option<String>,
    default_reasoning_effort: ReasoningEffort,
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    eprintln!(
        "muse-me server listening on http://{addr} (model={model_name}, backend={})",
        model.backend.describe()
    );

    let default_sys = Arc::new(default_system_prompt);
    let prefix_cache = Arc::new(PrefixCache::new());
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let model_ref = Arc::clone(&model);
        let name_ref = model_name.clone();
        let sys_ref = Arc::clone(&default_sys);
        let cache_ref = Arc::clone(&prefix_cache);
        thread::spawn(move || {
            if let Err(e) = handle_connection(
                stream,
                &model_ref,
                &name_ref,
                sys_ref.as_deref(),
                default_reasoning_effort,
                &cache_ref,
            ) {
                eprintln!("[server] request error: {e}");
            }
        });
    }
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    model: &MuseGlimmerModel,
    model_name: &str,
    default_system_prompt: Option<&str>,
    default_reasoning_effort: ReasoningEffort,
    prefix_cache: &PrefixCache,
) -> Result<()> {
    let Some(req) = http::read_http_request(&mut stream)? else {
        return Ok(());
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            http::write_response(&mut stream, "204 No Content", "text/plain", "")?;
        }
        ("GET", "/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"backend\":{},\"vision\":{},\"drafter\":{},\"prefix_cache\":true}}",
                json_quote(model_name),
                json_quote(&model.backend.describe()),
                model.vision.is_some(),
                model.drafter.is_some()
            );
            http::write_response(&mut stream, "200 OK", "application/json", &body)?;
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let now = unix_ts();
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{now},\"owned_by\":\"muse-me\"}}]}}",
                json_quote(model_name)
            );
            http::write_response(&mut stream, "200 OK", "application/json", &body)?;
        }
        ("GET", "/props") => {
            let n_ctx = model.config.text.max_position_embeddings;
            let body = format!(
                "{{\"default_generation_settings\":{{\"n_ctx\":{n_ctx}}},\"model_alias\":{},\"total_slots\":1,\"modalities\":{{\"vision\":{}}}}}",
                json_quote(model_name),
                model.vision.is_some()
            );
            http::write_response(&mut stream, "200 OK", "application/json", &body)?;
        }
        ("POST", "/v1/completions") => {
            openai::handle_completions(&mut stream, model, model_name, &req.body, prefix_cache)?;
        }
        ("POST", "/v1/chat/completions") => {
            openai::handle_chat_completions(
                &mut stream,
                model,
                model_name,
                &req.body,
                default_system_prompt,
                default_reasoning_effort,
                prefix_cache,
            )?;
        }
        _ => {
            let err = r#"{"error":{"message":"Not Found","type":"invalid_request_error"}}"#;
            http::write_response(&mut stream, "404 Not Found", "application/json", err)?;
        }
    }
    Ok(())
}

pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
