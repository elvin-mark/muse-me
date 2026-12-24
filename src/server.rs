//! Pure-Rust OpenAI-compatible HTTP/1.1 + SSE inference server.
//!
//! Exposes:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/completions`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming, text & multimodal `image_url`)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::image::RgbImage;
use crate::json::{json_quote, JsonValue};
use crate::model::sampler::SamplingParams;
use crate::model::{InferenceSession, MuseGlimmerModel};
use crate::protocol::{
    parse_assistant_output, ChannelEvent, ChannelStreamParser, ChatMessage, ToolCall, ToolChoice,
    ToolDefinition,
};
use crate::tokenizer::{format_chat_messages, ReasoningEffort};

struct PrefixCacheSlot {
    tokens: Vec<u32>,
    session: InferenceSession,
}

/// Thread-safe single-slot KV prefix cache for reusing system prompts and multi-turn chat KV
/// across consecutive HTTP requests.
struct PrefixCache {
    slot: Mutex<Option<PrefixCacheSlot>>,
}

impl PrefixCache {
    fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    fn checkout(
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
            return (model.new_session(prompt_ids.len() + max_tokens + 16), 0);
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

    fn checkin(&self, session: InferenceSession, prompt_ids: &[u32], gen_tokens: &[u32]) {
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

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(Error::Server("malformed HTTP request line".into()));
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn handle_connection(
    mut stream: TcpStream,
    model: &MuseGlimmerModel,
    model_name: &str,
    default_system_prompt: Option<&str>,
    default_reasoning_effort: ReasoningEffort,
    prefix_cache: &PrefixCache,
) -> Result<()> {
    let Some(req) = read_http_request(&mut stream)? else {
        return Ok(());
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            write_response(&mut stream, "204 No Content", "text/plain", "")?;
        }
        ("GET", "/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"backend\":{},\"vision\":{},\"drafter\":{},\"prefix_cache\":true}}",
                json_quote(model_name),
                json_quote(&model.backend.describe()),
                model.vision.is_some(),
                model.drafter.is_some()
            );
            write_response(&mut stream, "200 OK", "application/json", &body)?;
        }
        ("GET", "/v1/models") => {
            let now = unix_ts();
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{now},\"owned_by\":\"muse-me\"}}]}}",
                json_quote(model_name)
            );
            write_response(&mut stream, "200 OK", "application/json", &body)?;
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut stream, model, model_name, &req.body, prefix_cache)?;
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(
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
            write_response(&mut stream, "404 Not Found", "application/json", err)?;
        }
    }
    Ok(())
}

fn handle_completions(
    stream: &mut TcpStream,
    model: &MuseGlimmerModel,
    model_name: &str,
    body: &[u8],
    prefix_cache: &PrefixCache,
) -> Result<()> {
    let tok = match model.tokenizer.as_ref() {
        Some(t) => t,
        None => {
            write_error(
                stream,
                "500 Internal Server Error",
                "tokenizer.json not loaded",
            )?;
            return Ok(());
        }
    };
    let req_str =
        std::str::from_utf8(body).map_err(|_| Error::Server("invalid UTF-8 body".into()))?;
    let json = JsonValue::parse(req_str)?;
    let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(128);
    let stream_mode = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let params = parse_sampling_params(&json);

    let prompt_tokens = tok.encode(prompt);
    let (mut session, cached_tokens) = prefix_cache.checkout(model, &prompt_tokens, max_tokens);
    let id = format!("cmpl-{}", unix_ts());
    let created = unix_ts();

    if stream_mode {
        write_sse_headers(stream)?;
        let gen = model.generate_from_tokens_with_prefix(
            &mut session,
            &prompt_tokens,
            cached_tokens,
            max_tokens,
            &params,
            &[],
            |tid| {
                let piece = tok.decode_token(tid);
                let chunk = format!(
                    "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}\n\n",
                    json_quote(&id),
                    json_quote(model_name),
                    json_quote(&piece)
                );
                stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
            },
        )?;
        prefix_cache.checkin(session, &prompt_tokens, &gen);
        let done = format!(
            "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
            json_quote(&id),
            json_quote(model_name)
        );
        stream.write_all(done.as_bytes())?;
        stream.flush()?;
    } else {
        let gen = model.generate_from_tokens_with_prefix(
            &mut session,
            &prompt_tokens,
            cached_tokens,
            max_tokens,
            &params,
            &[],
            |_| true,
        )?;
        prefix_cache.checkin(session, &prompt_tokens, &gen);
        let text = tok.decode(&gen, true);
        let resp = format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}",
            json_quote(&id),
            json_quote(model_name),
            json_quote(&text),
            prompt_tokens.len(),
            gen.len(),
            prompt_tokens.len() + gen.len()
        );
        write_response(stream, "200 OK", "application/json", &resp)?;
    }
    Ok(())
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    model: &MuseGlimmerModel,
    model_name: &str,
    body: &[u8],
    default_system_prompt: Option<&str>,
    default_reasoning_effort: ReasoningEffort,
    prefix_cache: &PrefixCache,
) -> Result<()> {
    let tok = match model.tokenizer.as_ref() {
        Some(t) => t,
        None => {
            write_error(
                stream,
                "500 Internal Server Error",
                "tokenizer.json not loaded",
            )?;
            return Ok(());
        }
    };
    let req_str =
        std::str::from_utf8(body).map_err(|_| Error::Server("invalid UTF-8 body".into()))?;
    let json = JsonValue::parse(req_str)?;
    let Some(msg_arr) = json.get("messages").and_then(JsonValue::as_array) else {
        write_error(stream, "400 Bad Request", "missing 'messages' array")?;
        return Ok(());
    };

    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut first_image: Option<RgbImage> = None;

    for m in msg_arr {
        let role = m
            .get("role")
            .and_then(JsonValue::as_str)
            .unwrap_or("user")
            .to_string();
        let mut text_buf = String::new();
        if let Some(s) = m.get("content").and_then(JsonValue::as_str) {
            text_buf.push_str(s);
        } else if let Some(parts) = m.get("content").and_then(JsonValue::as_array) {
            for part in parts {
                match part.get("type").and_then(JsonValue::as_str) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(JsonValue::as_str) {
                            text_buf.push_str(t);
                        }
                    }
                    Some("image_url") => {
                        let url = part.get("image_url").and_then(|u| {
                            u.get("url")
                                .and_then(JsonValue::as_str)
                                .or_else(|| u.as_str())
                        });
                        if let Some(u) = url {
                            if first_image.is_none() {
                                first_image = Some(RgbImage::from_url_or_path(u)?);
                                text_buf.push_str("<|image_start|><|patch|><|image_end|>");
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let tool_calls = parse_incoming_tool_calls(m);
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        let name = m.get("name").and_then(JsonValue::as_str).map(str::to_string);
        messages.push(ChatMessage {
            role,
            content: text_buf,
            tool_calls,
            tool_call_id,
            name,
        });
    }

    let tools = parse_tools(&json);
    let tool_choice = parse_tool_choice(&json);

    let max_tokens = json
        .get("max_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(256);
    let stream_mode = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let params = parse_sampling_params(&json);

    let reasoning_effort = match json.get("reasoning_effort").and_then(JsonValue::as_str) {
        Some(s) => ReasoningEffort::parse(s).unwrap_or(default_reasoning_effort),
        None => default_reasoning_effort,
    };

    if let Some(sys) = default_system_prompt {
        if !sys.is_empty()
            && !messages
                .iter()
                .any(|m| m.role == "system" || m.role == "developer")
        {
            messages.insert(0, ChatMessage::simple("system", sys));
        }
    }

    let formatted = format_chat_messages(&messages, true, reasoning_effort, &tools, &tool_choice);
    // Stop only on `<|eot|>` (End of Turn); never stop on `<|eom|>` (End of Message).
    let mut stop_tokens = Vec::new();
    if let Some(eot) = tok.token_to_id("<|eot|>") {
        stop_tokens.push(eot);
    }

    let id = format!("chatcmpl-{}", unix_ts());
    let created = unix_ts();

    let (gen_tokens, prompt_len, cached_tokens) = if let Some(img) = first_image {
        let (mm_embeds, mm_tokens) = model.encode_image_rgb(&img.data, img.width, img.height)?;
        let (pre_str, suf_str) = formatted
            .split_once("<|patch|>")
            .unwrap_or(("", formatted.as_str()));
        let pre_ids = tok.encode(pre_str);
        let suf_ids = tok.encode(suf_str);
        let prompt_len = pre_ids.len() + mm_tokens + suf_ids.len();
        let mut session = model.new_session(prompt_len + max_tokens + 16);

        if stream_mode {
            write_sse_headers(stream)?;
            let mut parser = ChannelStreamParser::new();
            let mut tool_idx = 0usize;
            let gen = model.generate_multimodal(
                &mut session,
                &pre_ids,
                &mm_embeds,
                mm_tokens,
                &suf_ids,
                max_tokens,
                &params,
                &stop_tokens,
                |tid| {
                    let piece = tok.decode_token(tid);
                    emit_sse_events(
                        stream,
                        &id,
                        created,
                        model_name,
                        &parser.push(&piece),
                        &mut tool_idx,
                    )
                },
            )?;
            let tail = parser.finish();
            let _ = emit_sse_events(stream, &id, created, model_name, &tail, &mut tool_idx);
            let finish_reason = compute_finish_reason(tool_idx > 0, &gen, max_tokens, &stop_tokens);
            write_chat_sse_done(stream, &id, created, model_name, finish_reason)?;
            return Ok(());
        } else {
            let gen = model.generate_multimodal(
                &mut session,
                &pre_ids,
                &mm_embeds,
                mm_tokens,
                &suf_ids,
                max_tokens,
                &params,
                &stop_tokens,
                |_| true,
            )?;
            (gen, prompt_len, 0)
        }
    } else {
        let prompt_ids = tok.encode(&formatted);
        let prompt_len = prompt_ids.len();
        let (mut session, cached_tokens) = prefix_cache.checkout(model, &prompt_ids, max_tokens);

        if stream_mode {
            write_sse_headers(stream)?;
            let mut parser = ChannelStreamParser::new();
            let mut tool_idx = 0usize;
            let gen = model.generate_from_tokens_with_prefix(
                &mut session,
                &prompt_ids,
                cached_tokens,
                max_tokens,
                &params,
                &stop_tokens,
                |tid| {
                    let piece = tok.decode_token(tid);
                    emit_sse_events(
                        stream,
                        &id,
                        created,
                        model_name,
                        &parser.push(&piece),
                        &mut tool_idx,
                    )
                },
            )?;
            prefix_cache.checkin(session, &prompt_ids, &gen);
            let tail = parser.finish();
            let _ = emit_sse_events(stream, &id, created, model_name, &tail, &mut tool_idx);
            let finish_reason = compute_finish_reason(tool_idx > 0, &gen, max_tokens, &stop_tokens);
            write_chat_sse_done(stream, &id, created, model_name, finish_reason)?;
            return Ok(());
        } else {
            let gen = model.generate_from_tokens_with_prefix(
                &mut session,
                &prompt_ids,
                cached_tokens,
                max_tokens,
                &params,
                &stop_tokens,
                |_| true,
            )?;
            prefix_cache.checkin(session, &prompt_ids, &gen);
            (gen, prompt_len, cached_tokens)
        }
    };

    // Keep special tokens (`skip_special = false`) so the channel parser sees `<|message|>` / `<|eom|>`.
    let raw_output = tok.decode(&gen_tokens, false);
    let parsed = parse_assistant_output(&raw_output);
    let visible = parsed.visible_content();
    let finish_reason = compute_finish_reason(
        !parsed.tool_calls.is_empty(),
        &gen_tokens,
        max_tokens,
        &stop_tokens,
    );

    let mut msg_json = String::from("{\"role\":\"assistant\",\"content\":");
    if visible.is_empty() && !parsed.tool_calls.is_empty() {
        msg_json.push_str("null");
    } else {
        msg_json.push_str(&json_quote(&visible));
    }
    if !parsed.reasoning_content.is_empty() {
        msg_json.push_str(",\"reasoning_content\":");
        msg_json.push_str(&json_quote(&parsed.reasoning_content));
    }
    if !parsed.tool_calls.is_empty() {
        msg_json.push_str(",\"tool_calls\":[");
        for (idx, tc) in parsed.tool_calls.iter().enumerate() {
            if idx > 0 {
                msg_json.push(',');
            }
            msg_json.push_str(&format_tool_call_json(tc));
        }
        msg_json.push(']');
    }
    msg_json.push('}');

    let resp = format!(
        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{msg_json},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}",
        json_quote(&id),
        json_quote(model_name),
        json_quote(finish_reason),
        prompt_len,
        gen_tokens.len(),
        prompt_len + gen_tokens.len()
    );
    write_response(stream, "200 OK", "application/json", &resp)?;
    Ok(())
}

fn parse_incoming_tool_calls(msg: &JsonValue) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let Some(arr) = msg.get("tool_calls").and_then(JsonValue::as_array) else {
        return out;
    };
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(JsonValue::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("call_{}", idx + 1));
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let arguments = match func.get("arguments") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(other) => other.to_json_string(),
            None => "{}".to_string(),
        };
        out.push(ToolCall {
            id,
            name: name.to_string(),
            arguments,
        });
    }
    out
}

fn parse_tools(json: &JsonValue) -> Vec<ToolDefinition> {
    let mut out = Vec::new();
    let Some(arr) = json.get("tools").and_then(JsonValue::as_array) else {
        return out;
    };
    for item in arr {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let description = func
            .get("description")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        let parameters = func.get("parameters").cloned();
        out.push(ToolDefinition {
            name: name.to_string(),
            description,
            parameters,
        });
    }
    out
}

fn parse_tool_choice(json: &JsonValue) -> ToolChoice {
    match json.get("tool_choice") {
        Some(JsonValue::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(obj @ JsonValue::Object(_)) => obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(JsonValue::as_str)
            .or_else(|| obj.get("name").and_then(JsonValue::as_str))
            .map(|n| ToolChoice::Named(n.to_string()))
            .unwrap_or(ToolChoice::Auto),
        _ => ToolChoice::Auto,
    }
}

fn compute_finish_reason(
    has_tool_calls: bool,
    gen_tokens: &[u32],
    max_tokens: usize,
    stop_tokens: &[u32],
) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if gen_tokens.len() >= max_tokens
        && !gen_tokens.last().is_some_and(|t| stop_tokens.contains(t))
    {
        "length"
    } else {
        "stop"
    }
}

fn format_tool_call_json(tc: &ToolCall) -> String {
    format!(
        "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
        json_quote(&tc.id),
        json_quote(&tc.name),
        json_quote(&tc.arguments)
    )
}

fn emit_sse_events(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    events: &[ChannelEvent],
    tool_idx: &mut usize,
) -> bool {
    for ev in events {
        let ok = match ev {
            ChannelEvent::Reasoning(s) => {
                write_chat_sse_reasoning_delta(stream, id, created, model_name, s)
            }
            ChannelEvent::Commentary(s) | ChannelEvent::Content(s) => {
                write_chat_sse_delta(stream, id, created, model_name, s)
            }
            ChannelEvent::ToolCall(tc) => {
                let idx = *tool_idx;
                *tool_idx += 1;
                write_chat_sse_tool_call_delta(stream, id, created, model_name, idx, tc)
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

fn parse_sampling_params(json: &JsonValue) -> SamplingParams {
    SamplingParams {
        temperature: json
            .get("temperature")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.0),
        top_p: json.get("top_p").and_then(JsonValue::as_f32).unwrap_or(0.9),
        top_k: json
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(40),
        repeat_penalty: json
            .get("repeat_penalty")
            .and_then(JsonValue::as_f32)
            .unwrap_or(1.0),
        repeat_last_n: 64,
        seed: json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42),
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_error(stream: &mut TcpStream, status: &str, message: &str) -> Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
        json_quote(message)
    );
    write_response(stream, status, "application/json", &body)
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_chat_sse_delta(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    delta: &str,
) -> bool {
    let chunk = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
        json_quote(id),
        json_quote(model_name),
        json_quote(delta)
    );
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_chat_sse_reasoning_delta(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    delta: &str,
) -> bool {
    let chunk = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
        json_quote(id),
        json_quote(model_name),
        json_quote(delta)
    );
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_chat_sse_tool_call_delta(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    index: usize,
    tc: &ToolCall,
) -> bool {
    let chunk = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
        json_quote(id),
        json_quote(model_name),
        json_quote(&tc.id),
        json_quote(&tc.name),
        json_quote(&tc.arguments)
    );
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_chat_sse_done(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    finish_reason: &str,
) -> Result<()> {
    let done = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
        json_quote(id),
        json_quote(model_name),
        json_quote(finish_reason)
    );
    stream.write_all(done.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_tools_and_tool_choice() {
        let req = JsonValue::parse(
            r#"{
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object"}
                    }
                }],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
            }"#,
        )
        .unwrap();

        let tools = parse_tools(&req);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].description.as_deref(), Some("Get weather"));
        assert_eq!(
            parse_tool_choice(&req),
            ToolChoice::Named("get_weather".to_string())
        );

        let req_req = JsonValue::parse(r#"{"tool_choice":"required"}"#).unwrap();
        assert_eq!(parse_tool_choice(&req_req), ToolChoice::Required);
        let req_none = JsonValue::parse(r#"{"tool_choice":"none"}"#).unwrap();
        assert_eq!(parse_tool_choice(&req_none), ToolChoice::None);
    }

    #[test]
    fn computes_accurate_finish_reason() {
        assert_eq!(compute_finish_reason(true, &[1, 2], 10, &[99]), "tool_calls");
        assert_eq!(compute_finish_reason(false, &[1, 2, 3], 3, &[99]), "length");
        assert_eq!(compute_finish_reason(false, &[1, 2, 99], 3, &[99]), "stop");
        assert_eq!(compute_finish_reason(false, &[1, 2], 10, &[99]), "stop");
    }
}
