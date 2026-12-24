//! Configuration parser for HuggingFace `MuseGlimmerConfig` (`config.json`).

use std::fs;
use std::path::Path;

use crate::core::error::{Error, Result};
use crate::core::json::JsonValue;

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

/// Configuration for a DFlash / DFlash-2 speculative decoding draft model (`DFlash2DraftModel`).
#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub use_sliding_window: bool,
    pub layer_types: Vec<TextLayerType>,
    pub is_causal: bool,
    pub num_target_layers: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Optional logit output multiplier override (uses target model's when `None`).
    pub output_multiplier: Option<f32>,
    /// Optional logit softcapping override (uses target model's when `None`).
    pub final_logit_softcapping: Option<f32>,
    /// True when loaded from a GGUF checkpoint with interleaved `(2j, 2j+1)` RoPE.
    pub rope_interleaved: bool,
}

impl DFlashConfig {
    /// Load and parse a DFlash/DFlash-2 `config.json` from a directory or direct file path.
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

    /// Parse `DFlashConfig` from an already-parsed `JsonValue`.
    pub fn from_json(v: &JsonValue) -> Result<Self> {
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
            .unwrap_or(5);
        let num_attention_heads = v
            .get("num_attention_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(32);
        let num_key_value_heads = v
            .get("num_key_value_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(8);
        let head_dim = v
            .get("head_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(128);
        let max_position_embeddings = v
            .get("max_position_embeddings")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1_048_576);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f32)
            .unwrap_or(1e-5);
        let rope_theta = v
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(JsonValue::as_f32)
            .or_else(|| v.get("rope_theta").and_then(JsonValue::as_f32))
            .unwrap_or(500_000.0);
        let sliding_window = v
            .get("sliding_window")
            .and_then(JsonValue::as_usize)
            .unwrap_or(2048);
        let use_sliding_window = v
            .get("use_sliding_window")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let is_causal = v
            .get("is_causal")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let num_target_layers = v
            .get("num_target_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(52);

        let layer_types = if let Some(arr) = v.get("layer_types").and_then(JsonValue::as_array) {
            arr.iter()
                .map(|item| match item.as_str() {
                    Some("full_attention") => Ok(TextLayerType::FullAttention),
                    Some("sliding_attention") => Ok(TextLayerType::SlidingAttention),
                    other => Err(Error::Config(format!(
                        "unknown dflash layer_type: {other:?}"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?
        } else if use_sliding_window {
            vec![TextLayerType::SlidingAttention; num_hidden_layers]
        } else {
            vec![TextLayerType::FullAttention; num_hidden_layers]
        };

        if layer_types.len() != num_hidden_layers {
            return Err(Error::Config(
                "dflash layer_types length mismatch with num_hidden_layers".into(),
            ));
        }

        let df = v.get("dflash_config").unwrap_or(v);
        let block_size = df
            .get("block_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(16)
            .max(2);
        let mask_token_id = df
            .get("mask_token_id")
            .and_then(JsonValue::as_u64)
            .unwrap_or(201_818) as u32;
        let target_layer_ids = if let Some(arr) =
            df.get("target_layer_ids").and_then(JsonValue::as_array)
        {
            arr.iter()
                .map(|item| {
                    item.as_usize().ok_or_else(|| {
                        Error::Config("invalid integer in dflash_config.target_layer_ids".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![1, 13, 25, 37, 49]
        };
        if target_layer_ids.is_empty() {
            return Err(Error::Config(
                "dflash_config.target_layer_ids cannot be empty".into(),
            ));
        }

        let conv_kernel_size = df
            .get("conv_kernel_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(2);
        let conv_group_size = df
            .get("conv_group_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(16);
        let selector_rank = df
            .get("selector_rank")
            .and_then(JsonValue::as_usize)
            .unwrap_or(256);
        let selector_top_k = df
            .get("selector_top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(16);
        let output_multiplier = df
            .get("output_multiplier")
            .and_then(JsonValue::as_f32)
            .or_else(|| v.get("output_multiplier").and_then(JsonValue::as_f32));
        let final_logit_softcapping = df
            .get("final_logit_softcapping")
            .and_then(JsonValue::as_f32)
            .or_else(|| v.get("final_logit_softcapping").and_then(JsonValue::as_f32));

        Ok(Self {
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
            is_causal,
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
            rope_interleaved: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dflash2_draft_config() {
        let raw = r#"{
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-05,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "is_causal": false,
            "num_target_layers": 52,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            },
            "sliding_window": 2048,
            "use_sliding_window": true,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ]
        }"#;
        let root = JsonValue::parse(raw).unwrap();
        let cfg = DFlashConfig::from_json(&root).unwrap();
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.mask_token_id, 201_818);
        assert_eq!(cfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!(!cfg.is_causal);
        assert_eq!(cfg.sliding_window, 2048);
    }
}
