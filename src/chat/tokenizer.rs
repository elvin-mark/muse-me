//! Pure-Rust byte-level BPE tokenizer loading HuggingFace `tokenizer.json`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::core::error::{Error, Result};
use crate::core::json::JsonValue;
use crate::chat::protocol::{render_atem_tool_call, ChatMessage, ToolChoice, ToolDefinition};

/// Byte-level BPE tokenizer with special token support.
pub struct Tokenizer {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    /// Load a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let root = JsonValue::parse(&raw)?;
        Self::from_json(&root)
    }

    /// Construct from a parsed `tokenizer.json` root object.
    pub fn from_json(root: &JsonValue) -> Result<Self> {
        let model = root
            .get("model")
            .ok_or_else(|| Error::Tokenizer("missing 'model' section in tokenizer.json".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| Error::Tokenizer("missing 'model.vocab' in tokenizer.json".into()))?;

        let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .ok_or_else(|| Error::Tokenizer(format!("invalid vocab id for '{tok}'")))?
                as u32;
            max_id = max_id.max(id as usize);
            token_to_id.insert(tok.clone(), id);
        }

        let mut special_tokens = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(JsonValue::as_array) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(JsonValue::as_str),
                    item.get("id").and_then(JsonValue::as_u64),
                ) {
                    let id = id as u32;
                    max_id = max_id.max(id as usize);
                    token_to_id.insert(content.to_string(), id);
                    special_tokens.push((content.to_string(), id));
                }
            }
        }
        // Match longest special tokens first.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &token_to_id {
            id_to_token[id as usize] = tok.clone();
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(JsonValue::as_array) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            token_to_id,
            id_to_token,
            merges,
            special_tokens,
            byte_encoder,
            byte_decoder,
        })
    }

    /// Construct directly from vocabulary list, special tokens, and BPE merge pairs (used by GGUF).
    pub fn from_parts(
        id_to_token: Vec<String>,
        mut special_tokens: Vec<(String, u32)>,
        merge_pairs: Vec<(String, String)>,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (id, tok) in id_to_token.iter().enumerate() {
            token_to_id.insert(tok.clone(), id as u32);
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, pair) in merge_pairs.into_iter().enumerate() {
            merges.insert(pair, rank);
        }
        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();
        Self {
            token_to_id,
            id_to_token,
            merges,
            special_tokens,
            byte_encoder,
            byte_decoder,
        }
    }

    /// Look up a token ID by exact string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Look up the raw vocabulary piece for `id`.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    /// Encode text into token IDs, recognizing special tokens verbatim and applying byte-level BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            // Check if a special token starts at `cursor`
            if let Some((sp_str, sp_id)) = self
                .special_tokens
                .iter()
                .find(|(s, _)| !s.is_empty() && text[cursor..].starts_with(s.as_str()))
            {
                ids.push(*sp_id);
                cursor += sp_str.len();
                continue;
            }

            // Find next special token boundary
            let mut next_sp = text.len();
            for (sp_str, _) in &self.special_tokens {
                if sp_str.is_empty() {
                    continue;
                }
                if let Some(rel) = text[cursor..].find(sp_str.as_str()) {
                    let abs = cursor + rel;
                    if abs < next_sp {
                        next_sp = abs;
                    }
                }
            }

            let chunk = &text[cursor..next_sp];
            for piece in pre_tokenize(chunk) {
                self.encode_piece(piece, &mut ids);
            }
            cursor = next_sp;
        }
        ids
    }

    /// Append the raw UTF-8 bytes for a single token ID into `out`.
    pub fn decode_token_bytes(&self, id: u32, skip_special: bool, out: &mut Vec<u8>) {
        let Some(piece) = self.id_to_token(id) else {
            return;
        };
        let is_special = self.special_tokens.iter().any(|(_, sid)| *sid == id);
        if is_special {
            if !skip_special {
                out.extend_from_slice(piece.as_bytes());
            }
            return;
        }
        for ch in piece.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    /// Decode a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token ID into display text.
    pub fn decode_token(&self, id: u32) -> String {
        self.decode(&[id], false)
    }

    /// Create an incremental UTF-8 streaming decoder that buffers incomplete multi-byte
    /// UTF-8 sequences split across consecutive BPE tokens.
    pub fn streaming_decoder(&self) -> StreamingDecoder<'_> {
        StreamingDecoder {
            tok: self,
            buf: Vec::new(),
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].to_string())
            .collect();

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..(word.len() - 1) {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }

        for sym in word {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            }
        }
    }
}

/// Incremental UTF-8 streaming decoder that holds back incomplete multi-byte UTF-8 sequences
/// split across consecutive BPE tokens so they never stream as `\u{FFFD}`.
pub struct StreamingDecoder<'a> {
    tok: &'a Tokenizer,
    buf: Vec<u8>,
}

impl<'a> StreamingDecoder<'a> {
    /// Push the next generated token ID and return all newly completed valid UTF-8 text.
    pub fn push(&mut self, id: u32) -> String {
        self.tok.decode_token_bytes(id, false, &mut self.buf);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.buf[..valid]).expect("validated UTF-8"),
                        );
                        self.buf.drain(..valid);
                    }
                    if let Some(invalid_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.buf.drain(..invalid_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence; wait for subsequent tokens.
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flush any remaining incomplete bytes at end-of-generation.
    pub fn flush(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

/// Simple regex-free pre-tokenizer splitting on whitespace/punctuation runs (GPT-2/Llama style).
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
        } else {
            if bytes[i] == b' ' {
                i += 1;
            }
            if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else if i < bytes.len() && bytes[i].is_ascii_digit() {
                while i < bytes.len() && bytes[i].is_ascii_digit() && (i - start) < 4 {
                    i += 1;
                }
            } else if i == start {
                // Advance one UTF-8 char
                let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
        }
        parts.push(&text[start..i]);
    }
    parts
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

/// Reasoning effort level for Muse-Glimmer-1.5's native chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    #[default]
    XHigh,
}

impl ReasoningEffort {
    pub fn strength(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => Err(Error::InvalidArg(format!(
                "unsupported --reasoning-effort '{other}' (expected low, medium, high, or xhigh)"
            ))),
        }
    }
}

const MUSE_RECIPIENT_GUIDE: &str = "\
Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.";

/// Format Muse-Glimmer-1.5's native `<|start|>system<|message|>...<|eot|>` block,
/// matching the model's official Jinja `tokenizer.chat_template`.
pub fn format_system_block(
    instructions: Option<&str>,
    reasoning_effort: ReasoningEffort,
) -> String {
    format_system_block_with_tools(instructions, reasoning_effort, &[], &ToolChoice::Auto)
}

/// Format Muse-Glimmer-1.5's native `<|start|>system<|message|>...<|eot|>` block with optional
/// OpenAI tool declarations and `tool_choice` directives.
pub fn format_system_block_with_tools(
    instructions: Option<&str>,
    reasoning_effort: ReasoningEffort,
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
) -> String {
    let mut parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];

    let normalized_instr = instructions
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH")
        });

    let has_custom_strength = normalized_instr
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));

    if let Some(instr) = normalized_instr {
        parts.push(instr);
    }
    if !has_custom_strength {
        parts.push(format!("Reasoning strength: {}.", reasoning_effort.strength()));
    }

    let active_tools: Vec<&ToolDefinition> = match tool_choice {
        ToolChoice::None => Vec::new(),
        ToolChoice::Named(name) => tools.iter().filter(|t| t.name == *name).collect(),
        ToolChoice::Auto | ToolChoice::Required => tools.iter().collect(),
    };

    if !active_tools.is_empty() {
        let mut tool_section = String::from(
            "# Tools\n\n\
             You may invoke tools by addressing a message to the tool's recipient name \
             (`to=<tool_name>`) using ATEM XML syntax:\n\
             <atem:function_calls>\n\
             <atem:invoke name=\"tool_name\">\n\
             <atem:parameter name=\"param_name\">value</atem:parameter>\n\
             </atem:invoke>\n\
             </atem:function_calls>\n\n\
             Available tools:\n",
        );
        for t in &active_tools {
            tool_section.push_str(&format!("\n## {}\n", t.name));
            if let Some(desc) = t.description.as_deref().filter(|d| !d.is_empty()) {
                tool_section.push_str(desc);
                tool_section.push('\n');
            }
            if let Some(params) = &t.parameters {
                tool_section.push_str("Parameters JSON Schema: ");
                tool_section.push_str(&params.to_json_string());
                tool_section.push('\n');
            }
        }
        match tool_choice {
            ToolChoice::Required => {
                tool_section.push_str(
                    "\nYou MUST call at least one of the available tools in this turn.",
                );
            }
            ToolChoice::Named(name) => {
                tool_section.push_str(&format!(
                    "\nYou MUST call the `{name}` tool in this turn."
                ));
            }
            ToolChoice::Auto | ToolChoice::None => {}
        }
        parts.push(tool_section.trim_end().to_string());
    }

    let mut recipients: Vec<String> = vec![
        "\"self\"".to_string(),
        "\"commentary\"".to_string(),
        "\"user\"".to_string(),
    ];
    for t in &active_tools {
        recipients.push(format!("\"{}\"", t.name));
    }
    parts.push(format!(
        "{MUSE_RECIPIENT_GUIDE}\n\n# Valid recipients: {}.",
        recipients.join(", ")
    ));

    format!("<|start|>system<|message|>{}<|eot|>", parts.join("\n\n"))
}

/// Format structured [`ChatMessage`]s (supporting `tool_calls` and `role: "tool"` messages)
/// using Muse-Glimmer-1.5's native recipient & ATEM chat template.
pub fn format_chat_messages(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    reasoning_effort: ReasoningEffort,
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    let (instructions, rest) = if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            (Some(first.content.as_str()), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };

    out.push_str(&format_system_block_with_tools(
        instructions,
        reasoning_effort,
        tools,
        tool_choice,
    ));

    for msg in rest {
        if (msg.role == "system" || msg.role == "developer") && msg.content.is_empty() {
            continue;
        }
        if msg.role == "assistant" {
            if !msg.tool_calls.is_empty() {
                if !msg.content.is_empty() {
                    out.push_str("<|start|>assistant to=commentary<|message|>");
                    out.push_str(&msg.content);
                    out.push_str("<|eom|>");
                }
                for (idx, tc) in msg.tool_calls.iter().enumerate() {
                    out.push_str("<|start|>assistant to=");
                    out.push_str(&tc.name);
                    out.push_str("<|message|>");
                    out.push_str(&render_atem_tool_call(&tc.name, &tc.arguments));
                    if idx + 1 < msg.tool_calls.len() {
                        out.push_str("<|eom|>");
                    } else {
                        out.push_str("<|eot|>");
                    }
                }
            } else {
                out.push_str("<|start|>assistant to=user<|message|>");
                out.push_str(&msg.content);
                out.push_str("<|eot|>");
            }
        } else if msg.role == "tool" {
            let sender = msg
                .name
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("tool");
            out.push_str("<|start|>");
            out.push_str(sender);
            out.push_str("<|message|>");
            out.push_str(&msg.content);
            out.push_str("<|eot|>");
        } else {
            out.push_str("<|start|>");
            out.push_str(&msg.role);
            out.push_str("<|message|>");
            out.push_str(&msg.content);
            out.push_str("<|eot|>");
        }
    }

    if add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

/// Format a chat conversation using Muse-Glimmer-1.5's native `<|start|>...<|message|>` template
/// with an explicit `ReasoningEffort`.
pub fn format_chat_template_with_options(
    messages: &[(String, String)],
    add_generation_prompt: bool,
    reasoning_effort: ReasoningEffort,
) -> String {
    let structured: Vec<ChatMessage> = messages
        .iter()
        .map(|(r, c)| ChatMessage::simple(r.as_str(), c.as_str()))
        .collect();
    format_chat_messages(
        &structured,
        add_generation_prompt,
        reasoning_effort,
        &[],
        &ToolChoice::Auto,
    )
}

/// Format a chat conversation using Muse-Glimmer-1.5's native `<|start|>...<|message|>` template
/// (default `ReasoningEffort::XHigh`).
pub fn format_chat_template(messages: &[(String, String)], add_generation_prompt: bool) -> String {
    format_chat_template_with_options(messages, add_generation_prompt, ReasoningEffort::XHigh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_bpe_with_special_tokens() {
        let json = JsonValue::parse(
            r#"{
                "added_tokens": [{"id": 0, "content": "<|begin_of_text|>"}],
                "model": {
                    "vocab": {"h": 1, "i": 2, "hi": 3, "Ġ": 4},
                    "merges": ["h i"]
                }
            }"#,
        )
        .unwrap();
        let tok = Tokenizer::from_json(&json).unwrap();
        let ids = tok.encode("<|begin_of_text|>hi");
        assert_eq!(ids, vec![0, 3]);
        assert_eq!(tok.decode(&ids, true), "hi");

        let prompt = format_chat_template(&[("user".into(), "hello".into())], true);
        assert!(prompt.starts_with(
            "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"
        ));
        assert!(prompt.contains("Reasoning strength: 512."));
        assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));
        assert!(prompt.ends_with("<|start|>user<|message|>hello<|eot|><|start|>assistant"));

        let with_sys = format_chat_template_with_options(
            &[
                ("system".into(), "You are concise.".into()),
                ("user".into(), "hi".into()),
                ("assistant".into(), "hello!".into()),
                ("user".into(), "bye".into()),
            ],
            true,
            ReasoningEffort::Low,
        );
        assert!(with_sys.contains("You are concise."));
        assert!(with_sys.contains("Reasoning strength: 8."));
        assert!(with_sys.ends_with(
            "<|start|>user<|message|>hi<|eot|>\
             <|start|>assistant to=user<|message|>hello!<|eot|>\
             <|start|>user<|message|>bye<|eot|>\
             <|start|>assistant"
        ));
    }

    #[test]
    fn formats_tools_and_multi_turn_tool_calls_with_atem() {
        use crate::chat::protocol::{ChatMessage, ToolCall, ToolChoice, ToolDefinition};

        let tools = vec![ToolDefinition {
            name: "get_weather".into(),
            description: Some("Fetch current weather for a city.".into()),
            parameters: Some(
                JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#)
                    .unwrap(),
            ),
        }];

        let messages = vec![
            ChatMessage::simple("user", "What is the weather in Tokyo?"),
            ChatMessage {
                role: "assistant".into(),
                content: "Checking now.".into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Tokyo"}"#.into(),
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: r#"{"temp_c":21}"#.into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
                name: Some("get_weather".into()),
            },
        ];

        let rendered = format_chat_messages(
            &messages,
            true,
            ReasoningEffort::Medium,
            &tools,
            &ToolChoice::Auto,
        );
        assert!(rendered.contains("# Tools"));
        assert!(rendered.contains("## get_weather"));
        assert!(rendered.contains(
            "# Valid recipients: \"self\", \"commentary\", \"user\", \"get_weather\"."
        ));
        assert!(rendered.contains("<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"));
        assert!(rendered.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>"));
        assert!(rendered.contains("<atem:parameter name=\"city\">Tokyo</atem:parameter>"));
        assert!(rendered.contains("<|start|>get_weather<|message|>{\"temp_c\":21}<|eot|>"));
        assert!(rendered.ends_with("<|start|>assistant"));

        // ToolChoice::None should omit tool declarations and exclude tool recipients.
        let no_tools = format_chat_messages(
            &messages[..1],
            true,
            ReasoningEffort::Low,
            &tools,
            &ToolChoice::None,
        );
        assert!(!no_tools.contains("# Tools"));
        assert!(no_tools.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    }

    #[test]
    fn streaming_decoder_buffers_split_multibyte_utf8_tokens() {
        let (byte_enc, _) = build_gpt2_byte_tables();
        // Split 4-byte emoji 🚀 (F0 9F 9A 80) and 3-byte CJK 日 (E6 97 A5) across single-byte tokens.
        let raw_bytes = "🚀日!".as_bytes();
        let vocab: Vec<String> = raw_bytes
            .iter()
            .map(|&b| byte_enc[b as usize].to_string())
            .collect();
        let tok = Tokenizer::from_parts(vocab, Vec::new(), Vec::new());

        let mut dec = tok.streaming_decoder();
        let mut assembled = String::new();
        for id in 0..raw_bytes.len() as u32 {
            let chunk = dec.push(id);
            assert!(
                !chunk.contains('\u{FFFD}'),
                "split UTF-8 byte leaked replacement char: {chunk:?}"
            );
            assembled.push_str(&chunk);
        }
        assembled.push_str(&dec.flush());
        assert_eq!(assembled, "🚀日!");
    }
}
