//! Minimal HTTP/1.1 request parser and JSON / SSE response writers.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use crate::chat::protocol::ToolCall;
use crate::core::error::{Error, Result};
use crate::core::json::json_quote;

pub(crate) struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

pub(crate) fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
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

pub(crate) fn write_response(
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

pub(crate) fn write_error(stream: &mut TcpStream, status: &str, message: &str) -> Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
        json_quote(message)
    );
    write_response(stream, status, "application/json", &body)
}

pub(crate) fn write_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()?;
    Ok(())
}

pub(crate) fn write_chat_sse_delta(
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

pub(crate) fn write_chat_sse_reasoning_delta(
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

pub(crate) fn write_chat_sse_tool_call_delta(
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

pub(crate) fn write_chat_sse_done(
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
