//! OpenAI `/v1/completions` and `/v1/chat/completions` endpoint handlers.

use std::io::Write;
use std::net::TcpStream;

use crate::chat::protocol::{
    parse_assistant_output, ChannelEvent, ChannelStreamParser, ChatMessage, ToolCall, ToolChoice,
    ToolDefinition,
};
use crate::chat::tokenizer::{format_chat_messages, ReasoningEffort};
use crate::core::error::{Error, Result};
use crate::core::image::RgbImage;
use crate::core::json::{json_quote, JsonValue};
use crate::model::sampler::SamplingParams;
use crate::model::MuseGlimmerModel;

use super::http::{
    write_chat_sse_delta, write_chat_sse_done, write_chat_sse_reasoning_delta,
    write_chat_sse_tool_call_delta, write_error, write_response, write_sse_headers,
};
use super::{unix_ts, PrefixCache};

pub(crate) fn handle_completions(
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

pub(crate) fn handle_chat_completions(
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
