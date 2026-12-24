//! Shared synthetic model & DFlash-2 drafter builders for integration tests.
#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use muse_me::core::json::json_quote;

pub fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("muse_me_int_{tag}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn write_synthetic_hf_model(dir: &Path) {
    let vocab = 64usize;
    let hidden = 32usize;
    let inter = 64usize;
    let layers = 2usize;
    let n_heads = 2usize;
    let n_kv = 1usize;
    let head_dim = 16usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;

    let config_json = format!(
        r#"{{
  "text_config": {{
    "vocab_size": {vocab},
    "hidden_size": {hidden},
    "intermediate_size": {inter},
    "num_hidden_layers": {layers},
    "num_attention_heads": {n_heads},
    "num_key_value_heads": {n_kv},
    "head_dim": {head_dim},
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "sliding_window": 3,
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.2,
    "final_logit_softcapping": 20.0,
    "tie_word_embeddings": false,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "rope_parameters": {{"rope_theta": 500000.0}},
    "layer_types": ["sliding_attention", "full_attention"],
    "layer_rope_theta": [500000.0, 0.0]
  }}
}}"#
    );
    fs::write(dir.join("config.json"), config_json).unwrap();

    // Minimal tokenizer.json
    let mut vocab_entries = Vec::new();
    for i in 0..vocab {
        let tok = match i {
            0 => "<|pad|>".to_string(),
            1 => "<|begin_of_text|>".to_string(),
            2 => "<|end_of_text|>".to_string(),
            3 => "<|eot|>".to_string(),
            4 => "<|start|>".to_string(),
            5 => "<|message|>".to_string(),
            _ => format!("t{i}"),
        };
        vocab_entries.push(format!("{}:{i}", json_quote(&tok)));
    }
    let tok_json = format!(
        r#"{{"added_tokens":[{{"id":1,"content":"<|begin_of_text|>"}},{{"id":2,"content":"<|end_of_text|>"}},{{"id":3,"content":"<|eot|>"}},{{"id":4,"content":"<|start|>"}},{{"id":5,"content":"<|message|>"}}],"model":{{"vocab":{{{}}},"merges":[]}}}}"#,
        vocab_entries.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    // Build safetensors payload
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    tensors.push((
        "model.language_model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        deterministic_vec(vocab * hidden, 1, 0.1),
    ));
    tensors.push((
        "lm_head.weight".into(),
        vec![vocab, hidden],
        deterministic_vec(vocab * hidden, 2, 0.1),
    ));
    tensors.push((
        "model.language_model.norm.weight".into(),
        vec![hidden],
        deterministic_vec(hidden, 3, 0.2),
    ));

    for l in 0..layers {
        let base = 100 + (l as u64) * 20;
        for (idx, suffix) in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ]
        .iter()
        .enumerate()
        {
            tensors.push((
                format!("model.language_model.layers.{l}.{suffix}"),
                vec![hidden],
                deterministic_vec(hidden, base + idx as u64, 0.2),
            ));
        }
        tensors.push((
            format!("model.language_model.layers.{l}.self_attn.q_proj.weight"),
            vec![q_dim, hidden],
            deterministic_vec(q_dim * hidden, base + 5, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            deterministic_vec(kv_dim * hidden, base + 6, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            deterministic_vec(kv_dim * hidden, base + 7, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.self_attn.gate_proj.weight"),
            vec![q_dim, hidden],
            deterministic_vec(q_dim * hidden, base + 8, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.self_attn.o_proj.weight"),
            vec![hidden, q_dim],
            deterministic_vec(hidden * q_dim, base + 9, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            deterministic_vec(inter * hidden, base + 10, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.up_proj.weight"),
            vec![inter, hidden],
            deterministic_vec(inter * hidden, base + 11, 0.1),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden, inter],
            deterministic_vec(hidden * inter, base + 12, 0.1),
        ));
    }

    let mut header_parts = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in &tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            "{}:{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}",
            json_quote(name)
        ));
    }
    let header_str = format!("{{{}}}", header_parts.join(","));
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header_str.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(header_str.as_bytes());
    st_bytes.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), st_bytes).unwrap();
}

pub fn write_synthetic_dflash2_drafter(dir: &Path) {
    let vocab = 64usize;
    let hidden = 32usize;
    let inter = 64usize;
    let layers = 2usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 16usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let target_layer_ids = [0usize, 1usize];
    let fc_in = target_layer_ids.len() * hidden;
    let conv_kernel_size = 2usize;
    let conv_group_size = 16usize;
    let n_groups = hidden / conv_group_size;
    let conv_delta_dim = n_groups * conv_kernel_size;
    let selector_rank = 32usize;
    let selector_top_k = 8usize;

    let config_json = format!(
        r#"{{
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "hidden_size": {hidden},
  "intermediate_size": {inter},
  "num_hidden_layers": {layers},
  "num_attention_heads": {n_heads},
  "num_key_value_heads": {n_kv},
  "head_dim": {head_dim},
  "rms_norm_eps": 1e-5,
  "rope_parameters": {{ "rope_theta": 500000.0, "rope_type": "default" }},
  "vocab_size": {vocab},
  "max_position_embeddings": 128,
  "hidden_act": "silu",
  "attention_bias": false,
  "tie_word_embeddings": false,
  "is_causal": false,
  "num_target_layers": 2,
  "sliding_window": 3,
  "use_sliding_window": true,
  "layer_types": ["sliding_attention", "sliding_attention"],
  "dflash_config": {{
    "block_size": 5,
    "mask_token_id": 63,
    "target_layer_ids": [0, 1],
    "conv_kernel_size": {conv_kernel_size},
    "conv_group_size": {conv_group_size},
    "selector_rank": {selector_rank},
    "selector_top_k": {selector_top_k}
  }}
}}"#
    );
    fs::write(dir.join("config.json"), config_json).unwrap();

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    tensors.push((
        "fc.weight".into(),
        vec![hidden, fc_in],
        deterministic_vec(hidden * fc_in, 501, 0.1),
    ));
    tensors.push((
        "hidden_norm.weight".into(),
        vec![hidden],
        vec![1.0f32; hidden],
    ));
    tensors.push(("norm.weight".into(), vec![hidden], vec![1.0f32; hidden]));

    for l in 0..layers {
        let base = 600 + (l as u64) * 30;
        tensors.push((
            format!("layers.{l}.input_layernorm.weight"),
            vec![hidden],
            vec![1.0f32; hidden],
        ));
        tensors.push((
            format!("layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
            vec![1.0f32; hidden],
        ));
        tensors.push((
            format!("layers.{l}.self_attn.q_norm.weight"),
            vec![head_dim],
            vec![1.0f32; head_dim],
        ));
        tensors.push((
            format!("layers.{l}.self_attn.k_norm.weight"),
            vec![head_dim],
            vec![1.0f32; head_dim],
        ));
        tensors.push((
            format!("layers.{l}.self_attn.q_proj.weight"),
            vec![q_dim, hidden],
            deterministic_vec(q_dim * hidden, base + 1, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            deterministic_vec(kv_dim * hidden, base + 2, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            deterministic_vec(kv_dim * hidden, base + 3, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.self_attn.o_proj.weight"),
            vec![hidden, q_dim],
            deterministic_vec(hidden * q_dim, base + 4, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            deterministic_vec(inter * hidden, base + 5, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.mlp.up_proj.weight"),
            vec![inter, hidden],
            deterministic_vec(inter * hidden, base + 6, 0.1),
        ));
        tensors.push((
            format!("layers.{l}.mlp.down_proj.weight"),
            vec![hidden, inter],
            deterministic_vec(hidden * inter, base + 7, 0.1),
        ));
        let mut bk = vec![0.0f32; n_groups * conv_kernel_size];
        for g in 0..n_groups {
            bk[g * conv_kernel_size] = 1.0;
            bk[g * conv_kernel_size + 1] = 0.05;
        }
        for cname in ["attn_conv", "mlp_conv"] {
            tensors.push((
                format!("layers.{l}.{cname}.base_kernel"),
                vec![n_groups, conv_kernel_size],
                bk.clone(),
            ));
            tensors.push((
                format!("layers.{l}.{cname}.kernel_projection.weight"),
                vec![conv_delta_dim, hidden],
                deterministic_vec(conv_delta_dim * hidden, base + 10, 0.02),
            ));
        }
    }

    tensors.push((
        "candidate_selector.hidden_projection.weight".into(),
        vec![selector_rank, hidden],
        deterministic_vec(selector_rank * hidden, 901, 0.05),
    ));
    tensors.push((
        "candidate_selector.predecessor_codebook".into(),
        vec![vocab, selector_rank],
        deterministic_vec(vocab * selector_rank, 902, 0.05),
    ));
    tensors.push((
        "candidate_selector.successor_codebook".into(),
        vec![vocab, selector_rank],
        deterministic_vec(vocab * selector_rank, 903, 0.05),
    ));

    let mut header_parts = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in &tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            "{}:{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}",
            json_quote(name)
        ));
    }
    let header_str = format!("{{{}}}", header_parts.join(","));
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header_str.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(header_str.as_bytes());
    st_bytes.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), st_bytes).unwrap();
}

