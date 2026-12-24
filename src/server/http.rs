//! Minimal HTTP/1.1 request parser (Content-Length & chunked) and JSON / SSE response writers.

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
    let mut is_chunked = false;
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
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else {
        let mut buf = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut buf)?;
        }
        buf
    };

    Ok(Some(HttpRequest { method, path, body }))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let hex_part = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| Error::Server(format!("invalid HTTP chunk size '{hex_part}'")))?;
        if chunk_size == 0 {
            // Drain optional trailer headers until empty line.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        let start = body.len();
        body.resize(start + chunk_size, 0);
        reader.read_exact(&mut body[start..start + chunk_size])?;
        // Consume trailing CRLF after chunk payload.
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf)?;
    }
    Ok(body)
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

pub(crate) fn write_chat_sse_role(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
) -> Result<()> {
    let chunk = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
        json_quote(id),
        json_quote(model_name),
    );
    stream.write_all(chunk.as_bytes())?;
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_chat_sse_done(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model_name: &str,
    finish_reason: &str,
    usage: Option<(usize, usize, usize)>,
) -> Result<()> {
    let mut done = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
        json_quote(id),
        json_quote(model_name),
        json_quote(finish_reason)
    );
    if let Some((prompt_tokens, completion_tokens, cached_tokens)) = usage {
        let total = prompt_tokens + completion_tokens;
        done.push_str(&format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}\n\n",
            json_quote(id),
            json_quote(model_name),
        ));
    }
    done.push_str("data: [DONE]\n\n");
    stream.write_all(done.as_bytes())?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn decodes_http_chunked_transfer_encoding() {
        let wire = b"5\r\nHello\r\n7\r\n, world\r\n0\r\n\r\n";
        let mut cursor = Cursor::new(&wire[..]);
        let body = read_chunked_body(&mut cursor).unwrap();
        assert_eq!(body, b"Hello, world");
    }
}
