//! Muse-Glimmer-1.5 recipient channel parser and ATEM tool-calling protocol.
//!
//! Muse-Glimmer-1.5 structures assistant turns as one or more recipient-scoped
//! messages separated by `<|eom|>` (end of intermediate message) and terminated
//! by `<|eot|>` (end of turn):
//!
//! ```text
//! <|start|>assistant to=self<|message|>private reasoning<|eom|>
//! <|start|>assistant to=commentary<|message|>progress update<|eom|>
//! <|start|>assistant to=get_weather<|message|><atem:function_calls>
//! <atem:invoke name="get_weather">
//! <atem:parameter name="city">Tokyo</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eot|>
//! ```
//!
//! This module provides:
//! - OpenAI-compatible [`ToolDefinition`], [`ToolChoice`], [`ToolCall`], and [`ChatMessage`] types.
//! - ATEM XML serialization ([`render_atem_tool_call`]) and parsing ([`parse_atem_tool_calls`]).
//! - Incremental streaming channel parser ([`ChannelStreamParser`]) and batch helper
//!   ([`parse_assistant_output`]) that separate `to=self` (`reasoning_content`),
//!   `to=commentary`, `to=user` (`content`), and `to=<tool>` (`tool_calls`) while
//!   gracefully falling back to plain `content` for non-channel outputs.

use std::collections::BTreeMap;

use crate::core::json::JsonValue;

/// OpenAI function tool definition passed in `tools: [...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<JsonValue>,
}

/// OpenAI `tool_choice` directive.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// A parsed or incoming function tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Compact JSON object string of arguments (e.g. `{"city":"Tokyo"}`).
    pub arguments: String,
}

/// Structured chat message supporting OpenAI roles (`system`, `developer`, `user`, `assistant`, `tool`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

/// Muse-Glimmer recipient channel extracted from `to=<recipient><|message|>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Channel {
    /// `to=self`: private reasoning / chain-of-thought (`reasoning_content`).
    Self_,
    /// `to=commentary`: user-visible intermediate update.
    Commentary,
    /// `to=user`: final user-facing response (`content`).
    User,
    /// `to=<tool_name>`: tool invocation block (ATEM XML or JSON payload).
    Tool(String),
}

impl Channel {
    fn from_recipient(recipient: &str) -> Self {
        match recipient.trim() {
            "self" => Self::Self_,
            "commentary" => Self::Commentary,
            "user" | "" => Self::User,
            other => Self::Tool(other.to_string()),
        }
    }
}

/// Incremental event emitted by [`ChannelStreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChannelEvent {
    /// Delta text from `to=self` (`reasoning_content`).
    Reasoning(String),
    /// Delta text from `to=commentary`.
    Commentary(String),
    /// Delta text from `to=user` (or plain-text fallback).
    Content(String),
    /// Completed tool call parsed from a `to=<tool>` block (or embedded ATEM block).
    ToolCall(ToolCall),
}

/// Aggregated result of parsing a complete assistant generation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: String,
    pub commentary: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ParsedAssistantOutput {
    /// Combined user-visible text (`commentary` + `content`), preserving order.
    pub fn visible_content(&self) -> String {
        match (self.commentary.is_empty(), self.content.is_empty()) {
            (true, true) => String::new(),
            (true, false) => self.content.clone(),
            (false, true) => self.commentary.clone(),
            (false, false) => format!("{}\n\n{}", self.commentary.trim_end(), self.content),
        }
    }
}

const MSG_TAG: &str = "<|message|>";
const EOM_TAG: &str = "<|eom|>";
const EOT_TAG: &str = "<|eot|>";
const START_TAG: &str = "<|start|>";
const MAX_HEADER_LEN: usize = 160;

/// Escape XML attribute special characters (matches Muse-Glimmer `esc_attr`).
pub fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Unescape standard XML entities in attribute values or text.
pub fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(rem) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&apos;") {
            out.push('\'');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = rem;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

/// Render a tool call into Muse-Glimmer's native ATEM XML markup.
///
/// `arguments_json` is expected to be a JSON object string (e.g. `{"city":"Tokyo"}`).
/// If it is empty or not a JSON object, an empty `<atem:invoke name="..."></atem:invoke>` is rendered.
pub fn render_atem_tool_call(name: &str, arguments_json: &str) -> String {
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&escape_xml_attr(name));
    out.push_str("\">");

    if let Ok(JsonValue::Object(map)) = JsonValue::parse(arguments_json.trim()) {
        for (k, v) in &map {
            out.push_str("\n<atem:parameter name=\"");
            out.push_str(&escape_xml_attr(k));
            out.push_str("\">");
            match v {
                JsonValue::String(s) => out.push_str(s),
                other => out.push_str(&other.to_json_string()),
            }
            out.push_str("</atem:parameter>");
        }
    }

    out.push_str("\n</atem:invoke>\n</atem:function_calls>");
    out
}

/// Parse one or more ATEM `<atem:invoke>` blocks from `body` into OpenAI [`ToolCall`]s.
///
/// If no `<atem:invoke>` tags are present and `fallback_tool_name` is provided,
/// attempts to parse `body` as a JSON object argument payload for `fallback_tool_name`.
pub fn parse_atem_tool_calls(
    body: &str,
    fallback_tool_name: Option<&str>,
    next_id: &mut usize,
) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = body;

    while let Some(inv_start) = cursor.find("<atem:invoke") {
        let after_tag = &cursor[inv_start + "<atem:invoke".len()..];
        let Some(open_end) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..open_end];
        let raw_name = extract_xml_attr(attrs, "name")
            .or_else(|| fallback_tool_name.map(str::to_string))
            .unwrap_or_default();
        let invoke_rest = &after_tag[open_end + 1..];

        // Support self-closing `<atem:invoke name="foo" />` as well as `</atem:invoke>`.
        let (inner, next_cursor) = if attrs.trim_end().ends_with('/') {
            ("", invoke_rest)
        } else if let Some(close_pos) = invoke_rest.find("</atem:invoke>") {
            (
                &invoke_rest[..close_pos],
                &invoke_rest[close_pos + "</atem:invoke>".len()..],
            )
        } else {
            (invoke_rest, "")
        };

        let args_map = parse_atem_parameters(inner);
        let arguments = JsonValue::Object(args_map).to_json_string();

        if !raw_name.is_empty() {
            *next_id += 1;
            calls.push(ToolCall {
                id: format!("call_{}", *next_id),
                name: raw_name,
                arguments,
            });
        }

        cursor = next_cursor;
    }

    // Direct `<atem:parameter>` tags inside a `to=<tool_name>` block (without `<atem:invoke>` wrapper).
    if calls.is_empty() && body.contains("<atem:parameter") {
        if let Some(tool_name) = fallback_tool_name {
            if !tool_name.is_empty() {
                let args_map = parse_atem_parameters(body);
                if !args_map.is_empty() {
                    *next_id += 1;
                    calls.push(ToolCall {
                        id: format!("call_{}", *next_id),
                        name: tool_name.to_string(),
                        arguments: JsonValue::Object(args_map).to_json_string(),
                    });
                }
            }
        }
    }

    // Fallback: if a `to=<tool_name>` block emitted raw JSON instead of ATEM XML.
    if calls.is_empty() {
        if let Some(tool_name) = fallback_tool_name {
            let trimmed = body.trim();
            if !tool_name.is_empty() && !trimmed.is_empty() {
                if let Ok(JsonValue::Object(map)) = JsonValue::parse(trimmed) {
                    *next_id += 1;
                    calls.push(ToolCall {
                        id: format!("call_{}", *next_id),
                        name: tool_name.to_string(),
                        arguments: JsonValue::Object(map).to_json_string(),
                    });
                }
            }
        }
    }

    calls
}

fn extract_xml_attr(attrs: &str, attr_name: &str) -> Option<String> {
    let double_pat = format!("{attr_name}=\"");
    if let Some(pos) = attrs.find(&double_pat) {
        let val_start = &attrs[pos + double_pat.len()..];
        if let Some(end) = val_start.find('"') {
            return Some(unescape_xml(&val_start[..end]));
        }
    }
    let single_pat = format!("{attr_name}='");
    if let Some(pos) = attrs.find(&single_pat) {
        let val_start = &attrs[pos + single_pat.len()..];
        if let Some(end) = val_start.find('\'') {
            return Some(unescape_xml(&val_start[..end]));
        }
    }
    let bare_pat = format!("{attr_name}=");
    if let Some(pos) = attrs.find(&bare_pat) {
        let val_start = &attrs[pos + bare_pat.len()..];
        let end = val_start
            .find(|c: char| c.is_whitespace() || c == '/' || c == '>')
            .unwrap_or(val_start.len());
        if end > 0 {
            return Some(unescape_xml(&val_start[..end]));
        }
    }
    None
}

fn parse_atem_parameters(inner: &str) -> BTreeMap<String, JsonValue> {
    let mut map = BTreeMap::new();
    let mut cursor = inner;
    while let Some(p_start) = cursor.find("<atem:parameter") {
        let after_tag = &cursor[p_start + "<atem:parameter".len()..];
        let Some(open_end) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..open_end];
        let param_rest = &after_tag[open_end + 1..];
        let Some(close_pos) = param_rest.find("</atem:parameter>") else {
            break;
        };
        let raw_val = &param_rest[..close_pos];
        if let Some(key) = extract_xml_attr(attrs, "name") {
            map.insert(key, coerce_atem_param_value(raw_val));
        }
        cursor = &param_rest[close_pos + "</atem:parameter>".len()..];
    }
    map
}

/// Convert an ATEM parameter text payload into a typed `JsonValue`.
///
/// Exact JSON literals (`true`, `false`, `null`, JSON numbers, `{...}`, `[...]`)
/// are parsed as their JSON types; everything else is preserved verbatim as a JSON string.
fn coerce_atem_param_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return JsonValue::Bool(true);
    }
    if trimmed == "false" {
        return JsonValue::Bool(false);
    }
    if trimmed == "null" {
        return JsonValue::Null;
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(parsed) = JsonValue::parse(trimmed) {
            return parsed;
        }
    }
    if !trimmed.is_empty()
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
    {
        if let Ok(parsed @ JsonValue::Number(_)) = JsonValue::parse(trimmed) {
            // Avoid coercing leading-zero strings like "01234" (zip codes) into numbers.
            let has_leading_zero = (trimmed.starts_with('0') && trimmed.len() > 1 && !trimmed.starts_with("0."))
                || (trimmed.starts_with("-0") && trimmed.len() > 2 && !trimmed.starts_with("-0."));
            if !has_leading_zero {
                return parsed;
            }
        }
    }
    JsonValue::String(raw.to_string())
}

#[derive(Debug, Clone)]
enum ParserState {
    /// Waiting for `to=<recipient><|message|>` (optionally preceded by `<|start|>assistant`).
    ExpectHeader {
        buf: String,
        seen_channel: bool,
    },
    /// Inside a channel body until `<|eom|>` or `<|eot|>`.
    InBody {
        channel: Channel,
        holdback: String,
        tool_buf: String,
    },
    /// Fallback mode when output did not begin with a Muse-Glimmer channel header.
    PlainText {
        holdback: String,
    },
    /// Saw `<|eot|>`; ignore trailing tokens.
    Done,
}

/// Incremental streaming parser for Muse-Glimmer-1.5 recipient channels and ATEM tool calls.
pub struct ChannelStreamParser {
    state: ParserState,
    next_call_id: usize,
}

impl Default for ChannelStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelStreamParser {
    /// Create a new parser positioned right after the `<|start|>assistant` generation prompt.
    pub fn new() -> Self {
        Self {
            state: ParserState::ExpectHeader {
                buf: String::new(),
                seen_channel: false,
            },
            next_call_id: 0,
        }
    }

    /// Feed the next decoded token piece and return any complete channel events ready to emit.
    pub fn push(&mut self, piece: &str) -> Vec<ChannelEvent> {
        let mut events = Vec::new();
        if piece.is_empty() || matches!(self.state, ParserState::Done) {
            return events;
        }
        self.process(piece, &mut events);
        events
    }

    /// Flush any remaining buffered text or tool call at end-of-generation.
    pub fn finish(&mut self) -> Vec<ChannelEvent> {
        let mut events = Vec::new();
        let state = std::mem::replace(&mut self.state, ParserState::Done);
        match state {
            ParserState::ExpectHeader { buf, seen_channel } => {
                if !seen_channel && !buf.is_empty() {
                    let cleaned = strip_control_tags(&buf);
                    if !cleaned.is_empty() {
                        events.push(ChannelEvent::Content(cleaned));
                    }
                }
            }
            ParserState::InBody {
                channel,
                holdback,
                mut tool_buf,
            } => match channel {
                Channel::Tool(name) => {
                    tool_buf.push_str(&holdback);
                    let calls = parse_atem_tool_calls(&tool_buf, Some(&name), &mut self.next_call_id);
                    if calls.is_empty() && !tool_buf.trim().is_empty() {
                        let preview: String = tool_buf.trim().chars().take(160).collect();
                        eprintln!(
                            "[protocol] warning: could not parse tool block for to={name}: {preview:?}"
                        );
                    }
                    for tc in calls {
                        events.push(ChannelEvent::ToolCall(tc));
                    }
                }
                _ => {
                    let cleaned = strip_control_tags(&holdback);
                    if !cleaned.is_empty() {
                        emit_text_event(&channel, cleaned, &mut events);
                    }
                }
            },
            ParserState::PlainText { holdback } => {
                let cleaned = strip_control_tags(&holdback);
                if !cleaned.is_empty() {
                    events.push(ChannelEvent::Content(cleaned));
                }
            }
            ParserState::Done => {}
        }
        events
    }

    fn process(&mut self, input: &str, events: &mut Vec<ChannelEvent>) {
        let mut remaining = input.to_string();

        while !remaining.is_empty() {
            match &mut self.state {
                ParserState::Done => return,

                ParserState::ExpectHeader { buf, seen_channel } => {
                    buf.push_str(&remaining);
                    remaining.clear();

                    let msg_pos = buf.find(MSG_TAG);
                    let eot_pos = buf.find(EOT_TAG);

                    if let Some(mpos) = msg_pos {
                        if eot_pos.is_none_or(|epos| mpos < epos) {
                            let header = buf[..mpos].to_string();
                            let after = buf[mpos + MSG_TAG.len()..].to_string();
                            let channel = parse_header_channel(&header);
                            self.state = ParserState::InBody {
                                channel,
                                holdback: String::new(),
                                tool_buf: String::new(),
                            };
                            remaining = after;
                            continue;
                        }
                    }

                    if let Some(epos) = eot_pos {
                        if !*seen_channel {
                            let prefix = buf[..epos].to_string();
                            let cleaned = strip_control_tags(&prefix);
                            if !cleaned.is_empty() {
                                events.push(ChannelEvent::Content(cleaned));
                            }
                        }
                        self.state = ParserState::Done;
                        return;
                    }

                    // If we haven't seen any channel yet and the buffer clearly cannot be a
                    // Muse-Glimmer header, immediately fall back to plain text so streaming
                    // latency stays minimal for non-channel models.
                    if !*seen_channel && !could_be_header_prefix(buf) {
                        let flushed = std::mem::take(buf);
                        self.state = ParserState::PlainText {
                            holdback: String::new(),
                        };
                        remaining = flushed;
                        continue;
                    }

                    // Safety cap if header never terminates with `<|message|>`.
                    if buf.len() > MAX_HEADER_LEN {
                        let flushed = std::mem::take(buf);
                        let was_seen = *seen_channel;
                        self.state = ParserState::PlainText {
                            holdback: String::new(),
                        };
                        if !was_seen {
                            remaining = flushed;
                            continue;
                        }
                    }
                    return;
                }

                ParserState::InBody {
                    channel,
                    holdback,
                    tool_buf,
                } => {
                    holdback.push_str(&remaining);
                    remaining.clear();

                    if let Some((pos, tag)) = find_earliest_body_terminator(holdback) {
                        let before = holdback[..pos].to_string();
                        let after = holdback[pos + tag.len()..].to_string();
                        let chan = channel.clone();

                        match &chan {
                            Channel::Tool(name) => {
                                tool_buf.push_str(&before);
                                let completed = std::mem::take(tool_buf);
                                let calls = parse_atem_tool_calls(
                                    &completed,
                                    Some(name),
                                    &mut self.next_call_id,
                                );
                                if calls.is_empty() && !completed.trim().is_empty() {
                                    let preview: String = completed.trim().chars().take(160).collect();
                                    eprintln!(
                                        "[protocol] warning: could not parse tool block for to={name}: {preview:?}"
                                    );
                                }
                                for tc in calls {
                                    events.push(ChannelEvent::ToolCall(tc));
                                }
                            }
                            _ => {
                                if !before.is_empty() {
                                    emit_text_event(&chan, before, events);
                                }
                            }
                        }

                        if tag == EOT_TAG {
                            self.state = ParserState::Done;
                            return;
                        } else if tag == EOM_TAG {
                            self.state = ParserState::ExpectHeader {
                                buf: String::new(),
                                seen_channel: true,
                            };
                            remaining = after;
                            continue;
                        } else {
                            // `<|start|>` directly starting a new header without `<|eom|>`.
                            self.state = ParserState::ExpectHeader {
                                buf: format!("{START_TAG}{after}"),
                                seen_channel: true,
                            };
                            return;
                        }
                    }

                    // No complete terminator yet; hold back any trailing prefix that could be
                    // the start of `<|eom|>`, `<|eot|>`, or `<|start|>`.
                    let keep = trailing_tag_prefix_len(holdback);
                    let emit_len = holdback.len() - keep;
                    if emit_len > 0 {
                        let ready = holdback[..emit_len].to_string();
                        holdback.drain(..emit_len);
                        match channel {
                            Channel::Tool(_) => tool_buf.push_str(&ready),
                            _ => emit_text_event(channel, ready, events),
                        }
                    }
                    return;
                }

                ParserState::PlainText { holdback } => {
                    holdback.push_str(&remaining);
                    remaining.clear();

                    if let Some((pos, tag)) = find_earliest_body_terminator(holdback) {
                        let before = holdback[..pos].to_string();
                        let after = holdback[pos + tag.len()..].to_string();
                        if !before.is_empty() {
                            events.push(ChannelEvent::Content(before));
                        }
                        if tag == EOT_TAG {
                            self.state = ParserState::Done;
                            return;
                        }
                        holdback.clear();
                        remaining = after;
                        continue;
                    }

                    let keep = trailing_tag_prefix_len(holdback);
                    let emit_len = holdback.len() - keep;
                    if emit_len > 0 {
                        let ready = holdback[..emit_len].to_string();
                        holdback.drain(..emit_len);
                        events.push(ChannelEvent::Content(ready));
                    }
                    return;
                }
            }
        }
    }
}

/// Batch helper that parses a complete raw assistant generation string into
/// `reasoning_content`, `commentary`, `content`, and `tool_calls`.
pub fn parse_assistant_output(raw: &str) -> ParsedAssistantOutput {
    let mut parser = ChannelStreamParser::new();
    let mut out = ParsedAssistantOutput::default();
    let mut all_events = parser.push(raw);
    all_events.extend(parser.finish());
    for ev in all_events {
        match ev {
            ChannelEvent::Reasoning(s) => out.reasoning_content.push_str(&s),
            ChannelEvent::Commentary(s) => out.commentary.push_str(&s),
            ChannelEvent::Content(s) => out.content.push_str(&s),
            ChannelEvent::ToolCall(tc) => out.tool_calls.push(tc),
        }
    }
    out
}

fn emit_text_event(channel: &Channel, text: String, events: &mut Vec<ChannelEvent>) {
    match channel {
        Channel::Self_ => events.push(ChannelEvent::Reasoning(text)),
        Channel::Commentary => events.push(ChannelEvent::Commentary(text)),
        Channel::User => events.push(ChannelEvent::Content(text)),
        Channel::Tool(_) => {}
    }
}

fn parse_header_channel(header: &str) -> Channel {
    let trimmed = header.trim();
    if let Some(idx) = trimmed.rfind("to=") {
        let recipient = trimmed[idx + 3..]
            .split_whitespace()
            .next()
            .unwrap_or("");
        Channel::from_recipient(recipient)
    } else {
        Channel::User
    }
}

/// Returns `true` if `buf` could still be the prefix of a Muse-Glimmer channel header
/// like ` to=self<|message|>`, `to=user<|message|>`, `<|message|>`, or `<|start|>assistant to=...<|message|>`.
fn could_be_header_prefix(buf: &str) -> bool {
    let trimmed = buf.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains('\n') {
        return false;
    }
    const PREFIXES: [&str; 4] = ["to=", "<|message|>", "<|start|>", "assistant"];
    for pat in PREFIXES {
        if trimmed.starts_with(pat) || pat.starts_with(trimmed) {
            return true;
        }
    }
    false
}

fn find_earliest_body_terminator(s: &str) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for tag in [EOM_TAG, EOT_TAG, START_TAG] {
        if let Some(pos) = s.find(tag) {
            if best.is_none_or(|(bpos, _)| pos < bpos) {
                best = Some((pos, tag));
            }
        }
    }
    best
}

fn trailing_tag_prefix_len(s: &str) -> usize {
    let mut max_keep = 0usize;
    for tag in [EOM_TAG, EOT_TAG, START_TAG] {
        let max_len = (tag.len() - 1).min(s.len());
        for len in 1..=max_len {
            if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
                max_keep = max_keep.max(len);
            }
        }
    }
    max_keep
}

fn strip_control_tags(s: &str) -> String {
    s.replace(EOT_TAG, "")
        .replace(EOM_TAG, "")
        .replace(START_TAG, "")
        .replace(MSG_TAG, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_reasoning_and_user_content_batch_and_streaming() {
        let raw = " to=self<|message|>Let me think step by step.<|eom|><|start|>assistant to=user<|message|>The answer is 42.<|eot|>";

        let parsed = parse_assistant_output(raw);
        assert_eq!(parsed.reasoning_content, "Let me think step by step.");
        assert_eq!(parsed.commentary, "");
        assert_eq!(parsed.content, "The answer is 42.");
        assert!(parsed.tool_calls.is_empty());

        // Stream 1 byte/char at a time to stress-test tag holdback boundaries.
        let mut parser = ChannelStreamParser::new();
        let mut streamed = ParsedAssistantOutput::default();
        for ch in raw.chars() {
            let mut s = [0u8; 4];
            for ev in parser.push(ch.encode_utf8(&mut s)) {
                match ev {
                    ChannelEvent::Reasoning(t) => streamed.reasoning_content.push_str(&t),
                    ChannelEvent::Commentary(t) => streamed.commentary.push_str(&t),
                    ChannelEvent::Content(t) => streamed.content.push_str(&t),
                    ChannelEvent::ToolCall(tc) => streamed.tool_calls.push(tc),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ChannelEvent::Reasoning(t) => streamed.reasoning_content.push_str(&t),
                ChannelEvent::Commentary(t) => streamed.commentary.push_str(&t),
                ChannelEvent::Content(t) => streamed.content.push_str(&t),
                ChannelEvent::ToolCall(tc) => streamed.tool_calls.push(tc),
            }
        }
        assert_eq!(streamed, parsed);
    }

    #[test]
    fn parses_commentary_and_multiple_atem_tool_calls() {
        let raw = "\
 to=self<|message|>Need weather and time.<|eom|>\
<|start|>assistant to=commentary<|message|>Checking Tokyo weather...<|eom|>\
<|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name=\"get_weather\">
<atem:parameter name=\"city\">Tokyo</atem:parameter>
<atem:parameter name=\"days\">3</atem:parameter>
<atem:parameter name=\"metric\">true</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|>\
<|start|>assistant to=get_time<|message|><atem:function_calls>
<atem:invoke name=\"get_time\">
<atem:parameter name=\"tz\">Asia/Tokyo</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>";

        let parsed = parse_assistant_output(raw);
        assert_eq!(parsed.reasoning_content, "Need weather and time.");
        assert_eq!(parsed.commentary, "Checking Tokyo weather...");
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].id, "call_1");
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            r#"{"city":"Tokyo","days":3,"metric":true}"#
        );
        assert_eq!(parsed.tool_calls[1].id, "call_2");
        assert_eq!(parsed.tool_calls[1].name, "get_time");
        assert_eq!(parsed.tool_calls[1].arguments, r#"{"tz":"Asia/Tokyo"}"#);
    }

    #[test]
    fn falls_back_to_plain_content_when_no_channel_header() {
        let mut parser = ChannelStreamParser::new();
        let mut out = String::new();
        for tok in ["Hello", " world", "!", "<|eot|>"] {
            for ev in parser.push(tok) {
                match ev {
                    ChannelEvent::Content(s) => out.push_str(&s),
                    other => panic!("unexpected non-content event: {other:?}"),
                }
            }
        }
        assert_eq!(out, "Hello world!");
    }

    #[test]
    fn roundtrips_atem_tool_call_with_escaped_attrs() {
        let rendered = render_atem_tool_call(
            "search_docs",
            r#"{"query":"a & b","limit":5,"nested":{"k":"v"}}"#,
        );
        assert!(rendered.contains("<atem:invoke name=\"search_docs\">"));
        assert!(rendered.contains("<atem:parameter name=\"query\">a & b</atem:parameter>"));
        assert!(rendered.contains("<atem:parameter name=\"limit\">5</atem:parameter>"));

        let mut id = 0;
        let parsed = parse_atem_tool_calls(&rendered, None, &mut id);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "search_docs");
        assert_eq!(
            parsed[0].arguments,
            r#"{"limit":5,"nested":{"k":"v"},"query":"a & b"}"#
        );
    }

    #[test]
    fn preserves_leading_zero_numeric_strings() {
        let raw = r#" to=lookup<|message|><atem:function_calls>
<atem:invoke name="lookup">
<atem:parameter name="zip">02139</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>"#;
        let parsed = parse_assistant_output(raw);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"zip":"02139"}"#);
    }

    #[test]
    fn parses_direct_atem_parameters_and_unquoted_attr_names() {
        let raw = " to=write<|message|><atem:parameter name=content>#include <stdio.h>\nint main(void) { return 0; }\n</atem:parameter>\n<atem:parameter name=\"path\">/root/test/hello.c</atem:parameter><|eot|>";
        let parsed = parse_assistant_output(raw);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "write");
        let args = JsonValue::parse(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args.get("path").and_then(JsonValue::as_str), Some("/root/test/hello.c"));
        assert!(args
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("#include <stdio.h>"));
    }
}
