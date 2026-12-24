//! Zero-dependency GGUF v2/v3 parser, llama.cpp tensor name mapper,
//! metadata-to-config extractor, and embedded BPE tokenizer extractor.

use std::collections::HashMap;

use crate::model::config::{
    DFlashConfig, MuseGlimmerConfig, TextConfig, TextLayerType, VisionConfig, VisionLayerType,
};
use crate::core::error::{Error, Result};
use crate::core::tensor::DType;
use crate::chat::tokenizer::Tokenizer;

/// 4-byte GGUF file magic.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Dynamically typed GGUF metadata value.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::I8(v) if v >= 0 => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::I16(v) if v >= 0 => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::I32(v) => Some(v as f32),
            GgufValue::U64(v) => Some(v as f32),
            GgufValue::I64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Parsed tensor directory entry inside a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dtype: DType,
    /// Row-major shape (reversed from GGML's `[ne0, ne1, ...]`).
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

/// Parsed GGUF header + tensor directory.
pub struct ParsedGguf {
    pub meta: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Safetensors("GGUF cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(Error::Safetensors("unexpected EOF parsing GGUF".into()));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| Error::Safetensors(format!("invalid UTF-8 string in GGUF: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1024 * 1024));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(Error::Safetensors(format!(
                "unsupported GGUF metadata value type {other}"
            ))),
        }
    }
}

fn ggml_type_to_dtype(ggml_type: u32) -> Result<DType> {
    match ggml_type {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::GgmlQ4_0),
        8 => Ok(DType::GgmlQ8_0),
        12 => Ok(DType::GgmlQ4K),
        30 => Ok(DType::BF16),
        other => Err(Error::Safetensors(format!(
            "unsupported GGML tensor type id {other} (supported: F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, BF16=30)"
        ))),
    }
}

fn tensor_byte_len(dtype: DType, shape: &[usize]) -> usize {
    if shape.is_empty() {
        return 0;
    }
    let cols = *shape.last().unwrap();
    let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
    rows * dtype.row_bytes(cols)
}

/// Parse a GGUF v2 or v3 binary buffer into metadata and tensor byte ranges.
pub fn parse_gguf(bytes: &[u8]) -> Result<ParsedGguf> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_bytes(4)?;
    if magic != GGUF_MAGIC {
        return Err(Error::Safetensors("invalid GGUF magic".into()));
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(Error::Safetensors(format!(
            "unsupported GGUF version {version} (expected 2 or 3)"
        )));
    }
    let tensor_count = cur.read_u64()? as usize;
    let kv_count = cur.read_u64()? as usize;

    let mut meta = HashMap::with_capacity(kv_count);
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let vtype = cur.read_u32()?;
        let val = cur.read_value(vtype)?;
        meta.insert(key, val);
    }

    let alignment = meta
        .get("general.alignment")
        .and_then(GgufValue::as_usize)
        .unwrap_or(32)
        .max(1);

    struct RawInfo {
        name: String,
        dtype: DType,
        shape: Vec<usize>,
        rel_offset: usize,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let n_dims = cur.read_u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.read_u64()? as usize);
        }
        // Strip trailing singleton dims (e.g. llama.cpp writes [6656, 202048, 1, 1])
        while dims.len() > 1 && *dims.last().unwrap() == 1 {
            dims.pop();
        }
        // GGML stores [ne0, ne1, ...] (innermost first); reverse to row-major [rows, cols]
        dims.reverse();
        let ggml_type = cur.read_u32()?;
        let dtype = ggml_type_to_dtype(ggml_type)?;
        let rel_offset = cur.read_u64()? as usize;
        raw_tensors.push(RawInfo {
            name,
            dtype,
            shape: dims,
            rel_offset,
        });
    }

    let data_base = cur.pos.div_ceil(alignment) * alignment;
    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for rt in raw_tensors {
        let nbytes = tensor_byte_len(rt.dtype, &rt.shape);
        let data_start = data_base
            .checked_add(rt.rel_offset)
            .ok_or_else(|| Error::Safetensors(format!("GGUF offset overflow for '{}'", rt.name)))?;
        let data_end = data_start
            .checked_add(nbytes)
            .ok_or_else(|| Error::Safetensors(format!("GGUF size overflow for '{}'", rt.name)))?;
        if data_end > bytes.len() {
            return Err(Error::Safetensors(format!(
                "GGUF tensor '{}' ({data_start}..{data_end}) extends past EOF ({})",
                rt.name,
                bytes.len()
            )));
        }
        tensors.push(GgufTensorInfo {
            name: rt.name,
            dtype: rt.dtype,
            shape: rt.shape,
            data_start,
            data_end,
        });
    }

    Ok(ParsedGguf { meta, tensors })
}

/// Map standard llama.cpp GGUF tensor names to canonical Muse-Glimmer names.
pub fn map_gguf_tensor_name(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("embed_tokens.weight".into()),
        "output_norm.weight" => return Some("norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        "dflash.fc.weight" | "fc.weight" => return Some("fc.weight".into()),
        "dflash.hidden_norm.weight" | "hidden_norm.weight" | "enc.output_norm.weight" => {
            return Some("hidden_norm.weight".into())
        }
        "dflash.candidate_selector.hidden_projection.weight"
        | "candidate_selector.hidden_projection.weight"
        | "selector_hidden.weight" => {
            return Some("candidate_selector.hidden_projection.weight".into())
        }
        "dflash.candidate_selector.predecessor_codebook"
        | "candidate_selector.predecessor_codebook"
        | "selector_predecessor.weight" => {
            return Some("candidate_selector.predecessor_codebook".into())
        }
        "dflash.candidate_selector.successor_codebook"
        | "candidate_selector.successor_codebook"
        | "selector_successor.weight" => {
            return Some("candidate_selector.successor_codebook".into())
        }
        "v.patch_embd.weight" => {
            return Some("model.vision_tower.patch_embedder.patch_embedding.weight".into())
        }
        "v.patch_embd.weight.1" => {
            return Some("model.vision_tower.patch_embedder.patch_embedding.weight.1".into())
        }
        "v.position_embd.weight" => {
            return Some("model.vision_tower.patch_embedder.position_embedding_table.weight".into())
        }
        "v.pre_ln.weight" => return Some("model.vision_tower.ln_pre.weight".into()),
        "v.pre_ln.bias" => return Some("model.vision_tower.ln_pre.bias".into()),
        "v.post_ln.weight" => return Some("model.vision_tower.ln_post.weight".into()),
        "v.post_ln.bias" => return Some("model.vision_tower.ln_post.bias".into()),
        "mm.0.weight" | "mm.fc1.weight" => return Some("model.vision_adapter.fc1.weight".into()),
        "mm.1.weight" | "mm.fc2.weight" => return Some("model.vision_adapter.fc2.weight".into()),
        "mm.2.weight" => return Some("model.vision_adapter.fc2.weight".into()),
        "mm.proj.weight" | "mm.vision_projection.weight" => {
            return Some("model.vision_projection.weight".into())
        }
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((layer_s, suffix)) = rest.split_once('.') {
            let mapped = match suffix {
                "attn_norm.weight" => "input_layernorm.weight",
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_q_norm.weight" => "self_attn.q_norm.weight",
                "attn_k_norm.weight" => "self_attn.k_norm.weight",
                "attn_gate.weight" => "self_attn.gate_proj.weight",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "post_attention_norm.weight" => "post_attention_layernorm.weight",
                "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
                "attn_conv.base_kernel" | "attn_conv_base" => "attn_conv.base_kernel",
                "attn_conv.kernel_projection.weight" | "attn_conv_proj.weight" => {
                    "attn_conv.kernel_projection.weight"
                }
                "mlp_conv.base_kernel" | "ffn_conv_base" => "mlp_conv.base_kernel",
                "mlp_conv.kernel_projection.weight"
                | "mlp_conv_proj.weight"
                | "ffn_conv_proj.weight" => "mlp_conv.kernel_projection.weight",
                _ => return None,
            };
            return Some(format!("layers.{layer_s}.{mapped}"));
        }
    }

    if let Some(rest) = name.strip_prefix("v.blk.") {
        if let Some((layer_s, suffix)) = rest.split_once('.') {
            let mapped = match suffix {
                "ln1.weight" => "norm1.weight",
                "ln1.bias" => "norm1.bias",
                "attn_q.weight" => "attn.q_proj.weight",
                "attn_q.bias" => "attn.q_proj.bias",
                "attn_k.weight" => "attn.k_proj.weight",
                "attn_k.bias" => "attn.k_proj.bias",
                "attn_v.weight" => "attn.v_proj.weight",
                "attn_v.bias" => "attn.v_proj.bias",
                "attn_out.weight" => "attn.proj.weight",
                "attn_out.bias" => "attn.proj.bias",
                "ln2.weight" => "norm2.weight",
                "ln2.bias" => "norm2.bias",
                "ffn_up.weight" => "mlp.fc1.weight",
                "ffn_up.bias" => "mlp.fc1.bias",
                "ffn_down.weight" => "mlp.fc2.weight",
                "ffn_down.bias" => "mlp.fc2.bias",
                _ => return None,
            };
            return Some(format!("model.vision_tower.layers.{layer_s}.{mapped}"));
        }
    }

    None
}

/// Extract `MuseGlimmerConfig` from GGUF metadata when no `config.json` is present.
pub fn config_from_gguf(meta: &HashMap<String, GgufValue>) -> Result<MuseGlimmerConfig> {
    let arch = meta
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("muse_glimmer");

    let get_u = |suffix: &str| -> Option<usize> {
        meta.get(&format!("{arch}.{suffix}"))
            .or_else(|| meta.get(&format!("muse.{suffix}")))
            .and_then(GgufValue::as_usize)
    };
    let get_f = |suffix: &str| -> Option<f32> {
        meta.get(&format!("{arch}.{suffix}"))
            .or_else(|| meta.get(&format!("muse.{suffix}")))
            .and_then(GgufValue::as_f32)
    };

    let vocab_size = get_u("vocab_size")
        .or_else(|| {
            meta.get("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_array)
                .map(<[GgufValue]>::len)
        })
        .unwrap_or(202_048);
    let hidden_size = get_u("embedding_length").unwrap_or(6656);
    let intermediate_size = get_u("feed_forward_length").unwrap_or(19_968);
    let num_hidden_layers = get_u("block_count").unwrap_or(52);
    let num_attention_heads = get_u("attention.head_count").unwrap_or(32);
    let num_key_value_heads = get_u("attention.head_count_kv").unwrap_or(2);
    let head_dim = get_u("attention.key_length").unwrap_or(128);
    let max_position_embeddings = get_u("context_length").unwrap_or(131_072);
    let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
    let post_norm_eps = get_f("post_norm_eps").unwrap_or(1e-8);
    let sliding_window = get_u("attention.sliding_window").unwrap_or(2048);
    let qk_scale_factor = get_f("qk_scale_factor").unwrap_or(3.87);
    let output_multiplier = get_f("logit_scale")
        .or_else(|| get_f("output_multiplier"))
        .unwrap_or(0.196_116_14);
    let final_logit_softcapping = get_f("final_logit_softcapping").unwrap_or(20.0);
    let default_rope_theta = get_f("rope.freq_base").unwrap_or(500_000.0);

    let bos_token_id = meta
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufValue::as_u64)
        .unwrap_or(200_000) as u32;
    let eos_token_id = meta
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufValue::as_u64)
        .unwrap_or(200_001) as u32;
    let pad_token_id = meta
        .get("tokenizer.ggml.padding_token_id")
        .and_then(GgufValue::as_u64)
        .unwrap_or(200_018) as u32;

    let layer_types: Vec<TextLayerType> = if let Some(arr) = meta
        .get(&format!("{arch}.attention.sliding_window_pattern"))
        .and_then(GgufValue::as_array)
    {
        // llama.cpp sliding_window_pattern: 1 = sliding_attention, 0 = full_attention
        arr.iter()
            .map(|v| {
                if v.as_u64() == Some(0) || v.as_bool() == Some(false) {
                    TextLayerType::FullAttention
                } else {
                    TextLayerType::SlidingAttention
                }
            })
            .collect()
    } else if let Some(arr) = meta.get("muse.layer_types").and_then(GgufValue::as_array) {
        arr.iter()
            .map(|v| {
                if v.as_str() == Some("full_attention") || v.as_u64() == Some(1) {
                    TextLayerType::FullAttention
                } else {
                    TextLayerType::SlidingAttention
                }
            })
            .collect()
    } else {
        (0..num_hidden_layers)
            .map(|l| {
                if (num_hidden_layers - 1 - l).is_multiple_of(4) {
                    TextLayerType::FullAttention
                } else {
                    TextLayerType::SlidingAttention
                }
            })
            .collect()
    };

    let layer_rope_theta: Vec<f32> = if let Some(arr) = meta
        .get("muse.layer_rope_theta")
        .and_then(GgufValue::as_array)
    {
        arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect()
    } else {
        layer_types
            .iter()
            .map(|&lt| match lt {
                TextLayerType::SlidingAttention => default_rope_theta,
                TextLayerType::FullAttention => 0.0,
            })
            .collect()
    };

    // llama.cpp's `convert_hf_to_gguf.py` for `muse-glimmer` bakes `+1.0` into centered RMSNorm weights
    // and permutes Q/K weights to interleaved `(2j, 2j+1)` RoPE (`LLAMA_ROPE_TYPE_NORM`).
    let is_llamacpp_muse = arch == "muse-glimmer";
    let norms_precentered = is_llamacpp_muse;
    let rope_interleaved = is_llamacpp_muse;

    let text = TextConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        max_position_embeddings,
        rms_norm_eps,
        post_norm_eps,
        sliding_window,
        qk_scale_factor,
        output_multiplier,
        final_logit_softcapping,
        tie_word_embeddings: false,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        default_rope_theta,
        layer_types,
        layer_rope_theta,
        norms_precentered,
        rope_interleaved,
    };

    let has_vision = meta.contains_key("clip.vision.embedding_length")
        || meta.contains_key("muse.vision.hidden_size");
    let vision = if has_vision {
        let vget_u = |a: &str, b: &str| -> Option<usize> {
            meta.get(a)
                .or_else(|| meta.get(b))
                .and_then(GgufValue::as_usize)
        };
        let vget_f = |a: &str, b: &str| -> Option<f32> {
            meta.get(a)
                .or_else(|| meta.get(b))
                .and_then(GgufValue::as_f32)
        };
        let v_hidden =
            vget_u("clip.vision.embedding_length", "muse.vision.hidden_size").unwrap_or(1536);
        let v_inter = vget_u(
            "clip.vision.feed_forward_length",
            "muse.vision.intermediate_size",
        )
        .unwrap_or(8960);
        let v_layers =
            vget_u("clip.vision.block_count", "muse.vision.num_hidden_layers").unwrap_or(50);
        let v_heads = vget_u(
            "clip.vision.attention.head_count",
            "muse.vision.num_attention_heads",
        )
        .unwrap_or(16);
        let patch_size = vget_u("clip.vision.patch_size", "muse.vision.patch_size").unwrap_or(14);
        let patch_temporal =
            vget_u("muse.vision.patch_temporal", "clip.vision.patch_temporal").unwrap_or(2);
        let merge_size = meta
            .get("clip.vision.spatial_merge_size")
            .or_else(|| meta.get("muse.vision.merge_size"))
            .or_else(|| meta.get("clip.vision.merge_size"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(2);
        let pos_h =
            vget_u("muse.vision.pos_emb_height", "clip.vision.pos_emb_height").unwrap_or(32);
        let pos_w =
            vget_u("muse.vision.pos_emb_width", "clip.vision.pos_emb_width").unwrap_or(pos_h);
        let ln_eps = vget_f(
            "clip.vision.attention.layer_norm_epsilon",
            "muse.vision.layer_norm_eps",
        )
        .unwrap_or(1e-5);
        let rope_theta =
            vget_f("muse.vision.rope_theta", "clip.vision.rope.freq_base").unwrap_or(10_000.0);

        let v_layer_types = if let Some(arr) = meta
            .get("muse.vision.layer_types")
            .and_then(GgufValue::as_array)
        {
            arr.iter()
                .map(|v| {
                    if v.as_str() == Some("full_attention") || v.as_u64() == Some(1) {
                        VisionLayerType::FullAttention
                    } else {
                        VisionLayerType::WindowAttention
                    }
                })
                .collect()
        } else {
            (0..v_layers)
                .map(|l| {
                    if (l + 1).is_multiple_of(4) || l == v_layers - 1 {
                        VisionLayerType::FullAttention
                    } else {
                        VisionLayerType::WindowAttention
                    }
                })
                .collect()
        };

        // llama.cpp's `conversion/muse_glimmer.py` unpermutes vision `q_proj`/`k_proj`
        // (weights & biases) to interleaved `(2j, 2j+1)` RoPE (`LLAMA_ROPE_TYPE_NORM`).
        let vision_rope_interleaved = meta
            .get("clip.vision.projector_type")
            .and_then(GgufValue::as_str)
            .is_some_and(|s| s.starts_with("muse-glimmer"))
            || meta
                .get("general.type")
                .and_then(GgufValue::as_str)
                == Some("mmproj");

        Some(VisionConfig {
            hidden_size: v_hidden,
            intermediate_size: v_inter,
            num_hidden_layers: v_layers,
            num_attention_heads: v_heads,
            patch_size,
            patch_temporal,
            merge_size,
            pos_emb_height: pos_h,
            pos_emb_width: pos_w,
            layer_norm_eps: ln_eps,
            rope_theta,
            layer_types: v_layer_types,
            max_image_tokens: 4096,
            max_video_frame_tokens: 256,
            rope_interleaved: vision_rope_interleaved,
        })
    } else {
        None
    };

    let image_token_id = meta
        .get("muse.image_token_id")
        .and_then(GgufValue::as_u64)
        .unwrap_or(200_092) as u32;
    let video_token_id = meta
        .get("muse.video_token_id")
        .and_then(GgufValue::as_u64)
        .unwrap_or(200_091) as u32;
    let out_hidden_size = vision
        .as_ref()
        .map_or(0, |v| v.hidden_size * v.merge_size * v.merge_size);
    let projector_hidden_size = meta
        .get("muse.projector_hidden_size")
        .and_then(GgufValue::as_usize)
        .unwrap_or(out_hidden_size);

    Ok(MuseGlimmerConfig {
        text,
        vision,
        image_token_id,
        video_token_id,
        out_hidden_size,
        projector_hidden_size,
    })
}

/// Extract `DFlashConfig` from GGUF metadata when no `config.json` is present.
pub fn dflash_config_from_gguf(meta: &HashMap<String, GgufValue>) -> Result<DFlashConfig> {
    let arch = meta
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("dflash2");

    let get_u = |suffix: &str| -> Option<usize> {
        meta.get(&format!("{arch}.{suffix}"))
            .or_else(|| meta.get(&format!("dflash.{suffix}")))
            .or_else(|| meta.get(&format!("qwen3.{suffix}")))
            .and_then(GgufValue::as_usize)
    };
    let get_f = |suffix: &str| -> Option<f32> {
        meta.get(&format!("{arch}.{suffix}"))
            .or_else(|| meta.get(&format!("dflash.{suffix}")))
            .or_else(|| meta.get(&format!("qwen3.{suffix}")))
            .and_then(GgufValue::as_f32)
    };

    let vocab_size = get_u("vocab_size")
        .or_else(|| {
            meta.get("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_array)
                .map(<[GgufValue]>::len)
        })
        .unwrap_or(202_048);
    let hidden_size = get_u("embedding_length").unwrap_or(6656);
    let intermediate_size = get_u("feed_forward_length").unwrap_or(19_968);
    let num_hidden_layers = get_u("block_count").unwrap_or(5);
    let num_attention_heads = get_u("attention.head_count").unwrap_or(32);
    let num_key_value_heads = get_u("attention.head_count_kv").unwrap_or(8);
    let head_dim = get_u("attention.key_length").unwrap_or(128);
    let max_position_embeddings = get_u("context_length").unwrap_or(1_048_576);
    let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
    let rope_theta = get_f("rope.freq_base").unwrap_or(500_000.0);
    let sliding_window = get_u("attention.sliding_window").unwrap_or(2048);
    let use_sliding_window = meta
        .get("dflash.use_sliding_window")
        .or_else(|| meta.get(&format!("{arch}.use_sliding_window")))
        .and_then(GgufValue::as_bool)
        .unwrap_or(true);

    let layer_types: Vec<TextLayerType> = if let Some(arr) = meta
        .get(&format!("{arch}.attention.sliding_window_pattern"))
        .or_else(|| meta.get("dflash.layer_types"))
        .and_then(GgufValue::as_array)
    {
        arr.iter()
            .map(|v| {
                if v.as_str() == Some("full_attention")
                    || v.as_u64() == Some(0)
                    || v.as_bool() == Some(false)
                {
                    TextLayerType::FullAttention
                } else {
                    TextLayerType::SlidingAttention
                }
            })
            .collect()
    } else if use_sliding_window {
        vec![TextLayerType::SlidingAttention; num_hidden_layers]
    } else {
        vec![TextLayerType::FullAttention; num_hidden_layers]
    };

    let block_size = get_u("block_size").unwrap_or(16).max(2);
    let mask_token_id = get_u("mask_token_id")
        .or_else(|| {
            meta.get("tokenizer.ggml.mask_token_id")
                .and_then(GgufValue::as_usize)
        })
        .unwrap_or(201_818) as u32;
    let num_target_layers = get_u("num_target_layers").unwrap_or(52);
    let target_layer_ids: Vec<usize> = if let Some(arr) = meta
        .get("dflash.target_layer_ids")
        .or_else(|| meta.get(&format!("{arch}.target_layer_ids")))
        .and_then(GgufValue::as_array)
    {
        arr.iter().filter_map(GgufValue::as_usize).collect()
    } else if let Some(arr) = meta
        .get("dflash.target_layers")
        .or_else(|| meta.get(&format!("{arch}.target_layers")))
        .and_then(GgufValue::as_array)
    {
        // llama.cpp `dflash.target_layers` stores 1-based HF `hidden_states` indices (e.g. [2, 14, 26, 38, 50] -> [1, 13, 25, 37, 49]).
        arr.iter()
            .filter_map(GgufValue::as_usize)
            .map(|id| id.saturating_sub(1))
            .collect()
    } else {
        vec![1, 13, 25, 37, 49]
    };
    let target_layer_ids = if target_layer_ids.is_empty() {
        vec![1, 13, 25, 37, 49]
    } else {
        target_layer_ids
    };

    let conv_kernel_size = get_u("conv_kernel_size").unwrap_or(2);
    let conv_group_size = get_u("conv_group_size").unwrap_or(16);
    let selector_rank = get_u("selector_rank").unwrap_or(256);
    let selector_top_k = get_u("selector_top_k").unwrap_or(16);
    let output_multiplier = get_f("output_multiplier").or_else(|| get_f("logit_scale"));
    let final_logit_softcapping = get_f("final_logit_softcapping");
    let rope_interleaved = meta
        .get("dflash.rope_interleaved")
        .and_then(GgufValue::as_bool)
        .unwrap_or(false);

    Ok(DFlashConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        sliding_window,
        use_sliding_window,
        layer_types,
        is_causal: false,
        num_target_layers,
        block_size,
        mask_token_id,
        target_layer_ids,
        conv_kernel_size,
        conv_group_size,
        selector_rank,
        selector_top_k,
        output_multiplier,
        final_logit_softcapping,
        rope_interleaved,
    })
}

/// Extract a BPE `Tokenizer` from GGUF `tokenizer.ggml.*` metadata if present.
pub fn tokenizer_from_gguf(meta: &HashMap<String, GgufValue>) -> Option<Tokenizer> {
    let tokens_arr = meta.get("tokenizer.ggml.tokens")?.as_array()?;
    let mut vocab = Vec::with_capacity(tokens_arr.len());
    let mut special = Vec::new();
    let token_types = meta
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_array);

    for (id, item) in tokens_arr.iter().enumerate() {
        let s = item.as_str().unwrap_or("").to_string();
        let is_control = token_types
            .and_then(|tt| tt.get(id))
            .and_then(GgufValue::as_u64)
            .is_some_and(|t| t == 3 || t == 4);
        if is_control || (s.starts_with("<|") && s.ends_with("|>")) {
            special.push((s.clone(), id as u32));
        }
        vocab.push(s);
    }

    let mut merges = Vec::new();
    if let Some(m_arr) = meta
        .get("tokenizer.ggml.merges")
        .and_then(GgufValue::as_array)
    {
        for item in m_arr {
            if let Some(s) = item.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.push((a.to_string(), b.to_string()));
                }
            }
        }
    }

    Some(Tokenizer::from_parts(vocab, special, merges))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_llamacpp_text_and_vision_tensor_names() {
        assert_eq!(
            map_gguf_tensor_name("token_embd.weight").as_deref(),
            Some("embed_tokens.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.3.attn_q_norm.weight").as_deref(),
            Some("layers.3.self_attn.q_norm.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.3.post_ffw_norm.weight").as_deref(),
            Some("layers.3.post_feedforward_layernorm.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("v.blk.2.ffn_up.weight").as_deref(),
            Some("model.vision_tower.layers.2.mlp.fc1.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("mm.proj.weight").as_deref(),
            Some("model.vision_projection.weight")
        );
    }

    #[test]
    fn config_from_gguf_detects_llamacpp_muse_glimmer_conventions() {
        let mut meta = HashMap::new();
        meta.insert(
            "general.architecture".into(),
            GgufValue::String("muse-glimmer".into()),
        );
        meta.insert("muse-glimmer.block_count".into(), GgufValue::U32(4));
        meta.insert("muse-glimmer.embedding_length".into(), GgufValue::U32(64));
        meta.insert("muse-glimmer.logit_scale".into(), GgufValue::F32(0.25));
        meta.insert(
            "muse-glimmer.attention.sliding_window_pattern".into(),
            GgufValue::Array(vec![
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(0),
            ]),
        );

        let cfg = config_from_gguf(&meta).unwrap();
        assert!(cfg.text.norms_precentered);
        assert!(cfg.text.rope_interleaved);
        assert_eq!(cfg.text.output_multiplier, 0.25);
        assert_eq!(
            cfg.text.layer_types,
            vec![
                TextLayerType::SlidingAttention,
                TextLayerType::SlidingAttention,
                TextLayerType::SlidingAttention,
                TextLayerType::FullAttention,
            ]
        );
        assert_eq!(cfg.text.layer_rope_theta[3], 0.0);
        assert!(cfg.text.layer_rope_theta[0] > 0.0);
    }
}
