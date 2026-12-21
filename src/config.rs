//! Configuration parser for HuggingFace `MuseGlimmerConfig` (`config.json`).

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::json::JsonValue;

/// Per-layer attention pattern for the language model decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextLayerType {
    SlidingAttention,
    FullAttention,
}

/// Per-layer attention pattern for the vision transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionLayerType {
    WindowAttention,
    FullAttention,
}

/// Language model configuration (`text_config` in `config.json`).
#[derive(Debug, Clone)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub default_rope_theta: f32,
    pub layer_types: Vec<TextLayerType>,
    pub layer_rope_theta: Vec<f32>,
    /// True when loading llama.cpp GGUFs where `+1.0` was already baked into layer norm weights.
    pub norms_precentered: bool,
    /// True when loading llama.cpp GGUFs using interleaved `(2j, 2j+1)` RoPE (`LLAMA_ROPE_TYPE_NORM`).
    pub rope_interleaved: bool,
}

/// Vision transformer configuration (`vision_config` in `config.json`).
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub layer_types: Vec<VisionLayerType>,
    pub max_image_tokens: usize,
    pub max_video_frame_tokens: usize,
    /// True when loading llama.cpp `mmproj` GGUFs where vision `q_proj`/`k_proj`
    /// were unpermuted to interleaved `(2j, 2j+1)` RoPE (`LLAMA_ROPE_TYPE_NORM`).
    pub rope_interleaved: bool,
}

/// Top-level `MuseGlimmerConfig`.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub text: TextConfig,
    pub vision: Option<VisionConfig>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
}

impl MuseGlimmerConfig {
    /// Load and parse `config.json` from a HuggingFace model directory (or direct file path).
    pub fn from_path(path: &Path) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let raw = fs::read_to_string(&cfg_path)?;
        let root = JsonValue::parse(&raw)?;
        Self::from_json(&root)
    }

    /// Parse from an already-parsed `JsonValue`.
    pub fn from_json(root: &JsonValue) -> Result<Self> {
        let text_val = root.get("text_config").unwrap_or(root);
        let text = parse_text_config(text_val)?;
        let vision = root
            .get("vision_config")
            .map(parse_vision_config)
            .transpose()?;

        let image_token_id = root
            .get("image_token_id")
            .and_then(JsonValue::as_u64)
            .unwrap_or(200_092) as u32;
        let video_token_id = root
            .get("video_token_id")
            .and_then(JsonValue::as_u64)
            .unwrap_or(200_091) as u32;

        let default_out_hidden = vision
            .as_ref()
            .map(|v| v.hidden_size * v.merge_size * v.merge_size)
            .unwrap_or(0);
        let out_hidden_size = root
            .get("out_hidden_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(default_out_hidden);
        let projector_hidden_size = root
            .get("projector_hidden_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(out_hidden_size);

        Ok(Self {
            text,
            vision,
            image_token_id,
            video_token_id,
            out_hidden_size,
            projector_hidden_size,
        })
    }
}

fn parse_text_config(v: &JsonValue) -> Result<TextConfig> {
    let vocab_size = v
        .get("vocab_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(202_048);
    let hidden_size = v
        .get("hidden_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(6656);
    let intermediate_size = v
        .get("intermediate_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(19_968);
    let num_hidden_layers = v
        .get("num_hidden_layers")
        .and_then(JsonValue::as_usize)
        .unwrap_or(52);
    let num_attention_heads = v
        .get("num_attention_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(32);
    let num_key_value_heads = v
        .get("num_key_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2);
    let head_dim = v
        .get("head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(128);
    let max_position_embeddings = v
        .get("max_position_embeddings")
        .and_then(JsonValue::as_usize)
        .unwrap_or(131_072);
    let rms_norm_eps = v
        .get("rms_norm_eps")
        .and_then(JsonValue::as_f32)
        .unwrap_or(1e-5);
    let post_norm_eps = v
        .get("post_norm_eps")
        .and_then(JsonValue::as_f32)
        .unwrap_or(1e-8);
    let sliding_window = v
        .get("sliding_window")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2048);
    let qk_scale_factor = v
        .get("qk_scale_factor")
        .and_then(JsonValue::as_f32)
        .unwrap_or(3.87);
    let output_multiplier = v
        .get("output_multiplier")
        .and_then(JsonValue::as_f32)
        .unwrap_or(0.196_116_14);
    let final_logit_softcapping = v
        .get("final_logit_softcapping")
        .and_then(JsonValue::as_f32)
        .unwrap_or(20.0);
    let tie_word_embeddings = v
        .get("tie_word_embeddings")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let bos_token_id = v
        .get("bos_token_id")
        .and_then(JsonValue::as_u64)
        .unwrap_or(200_000) as u32;
    let eos_token_id = v
        .get("eos_token_id")
        .and_then(|ev| {
            ev.as_u64().or_else(|| {
                ev.as_array()
                    .and_then(|a| a.first())
                    .and_then(JsonValue::as_u64)
            })
        })
        .unwrap_or(200_001) as u32;
    let pad_token_id = v
        .get("pad_token_id")
        .and_then(JsonValue::as_u64)
        .unwrap_or(200_018) as u32;

    let default_rope_theta = v
        .get("rope_parameters")
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(JsonValue::as_f32)
        .or_else(|| v.get("rope_theta").and_then(JsonValue::as_f32))
        .unwrap_or(500_000.0);

    let layer_types = if let Some(arr) = v.get("layer_types").and_then(JsonValue::as_array) {
        arr.iter()
            .map(|item| match item.as_str() {
                Some("full_attention") => Ok(TextLayerType::FullAttention),
                Some("sliding_attention") => Ok(TextLayerType::SlidingAttention),
                other => Err(Error::Config(format!("unknown text layer_type: {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        // Default repeating [Local, Local, Local, Global] counted backward from last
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

    let layer_rope_theta: Vec<f32> =
        if let Some(arr) = v.get("layer_rope_theta").and_then(JsonValue::as_array) {
            arr.iter()
                .map(|item| item.as_f32().unwrap_or(0.0))
                .collect()
        } else {
            layer_types
                .iter()
                .map(|&lt| match lt {
                    TextLayerType::SlidingAttention => default_rope_theta,
                    TextLayerType::FullAttention => 0.0,
                })
                .collect()
        };

    if layer_types.len() != num_hidden_layers || layer_rope_theta.len() != num_hidden_layers {
        return Err(Error::Config(
            "layer_types / layer_rope_theta length mismatch with num_hidden_layers".into(),
        ));
    }

    Ok(TextConfig {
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
        tie_word_embeddings,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        default_rope_theta,
        layer_types,
        layer_rope_theta,
        norms_precentered: false,
        rope_interleaved: false,
    })
}

fn parse_vision_config(v: &JsonValue) -> Result<VisionConfig> {
    let hidden_size = v
        .get("hidden_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(1536);
    let intermediate_size = v
        .get("intermediate_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(6144);
    let num_hidden_layers = v
        .get("num_hidden_layers")
        .and_then(JsonValue::as_usize)
        .unwrap_or(50);
    let num_attention_heads = v
        .get("num_attention_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(16);
    let patch_size = v
        .get("patch_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(14);
    let patch_temporal = v
        .get("patch_temporal")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2);
    let merge_size = v
        .get("merge_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2);
    let pos_emb_height = v
        .get("pos_emb_height")
        .and_then(JsonValue::as_usize)
        .unwrap_or(24);
    let pos_emb_width = v
        .get("pos_emb_width")
        .and_then(JsonValue::as_usize)
        .unwrap_or(pos_emb_height);
    let layer_norm_eps = v
        .get("layer_norm_eps")
        .and_then(JsonValue::as_f32)
        .unwrap_or(1e-5);
    let rope_theta = v
        .get("rope_parameters")
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(JsonValue::as_f32)
        .or_else(|| v.get("rope_theta").and_then(JsonValue::as_f32))
        .unwrap_or(10_000.0);

    let layer_types = if let Some(arr) = v.get("layer_types").and_then(JsonValue::as_array) {
        arr.iter()
            .map(|item| match item.as_str() {
                Some("full_attention") => Ok(VisionLayerType::FullAttention),
                Some("window_attention") => Ok(VisionLayerType::WindowAttention),
                other => Err(Error::Config(format!(
                    "unknown vision layer_type: {other:?}"
                ))),
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..num_hidden_layers)
            .map(|l| {
                if (l + 1) % 4 == 0 || l == num_hidden_layers - 1 {
                    VisionLayerType::FullAttention
                } else {
                    VisionLayerType::WindowAttention
                }
            })
            .collect()
    };

    let max_image_tokens = v
        .get("max_image_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(4096);
    let max_video_frame_tokens = v
        .get("max_video_frame_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(256);

    Ok(VisionConfig {
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        patch_size,
        patch_temporal,
        merge_size,
        pos_emb_height,
        pos_emb_width,
        layer_norm_eps,
        rope_theta,
        layer_types,
        max_image_tokens,
        max_video_frame_tokens,
        rope_interleaved: false,
    })
}
