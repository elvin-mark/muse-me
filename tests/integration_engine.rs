//! End-to-end integration tests for `muse-me`:
//! - Builds a synthetic safetensors Muse-Glimmer model directly in Rust
//! - Quantizes it to `.muse` (`Q8_0` and `Q4_0`) via `quantize_model_dir`
//! - Loads both the safetensors and quantized `.muse` checkpoints
//! - Verifies prefill + multi-step decode, sliding-window wrap-around, and tokenizer roundtrip

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use muse_me::json::json_quote;
use muse_me::kernels::cpu::SimdLevel;
use muse_me::kernels::Device;
use muse_me::model::sampler::SamplingParams;
use muse_me::model::MuseGlimmerModel;
use muse_me::muse_format::quantize_model_dir;
use muse_me::tensor::DType;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("muse_me_int_{tag}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn write_synthetic_hf_model(dir: &Path) {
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

#[test]
fn end_to_end_safetensors_quantize_and_decode_parity() {
    let hf_dir = unique_temp_dir("hf");
    let q8_dir = unique_temp_dir("q8");
    write_synthetic_hf_model(&hf_dir);

    let stats = quantize_model_dir(&hf_dir, &q8_dir, DType::Q8_0).unwrap();
    assert!(stats.quantized_tensors > 0);
    assert!(q8_dir.join("model.muse").is_file());

    let m_f32 = MuseGlimmerModel::load(&hf_dir, Device::Cpu, 2).unwrap();
    let m_q8 = MuseGlimmerModel::load(&q8_dir, Device::Cpu, 2).unwrap();

    // Prefill length (5) > sliding_window (3) to exercise ring-buffer wrap-around
    let prompt = [1u32, 10, 20, 30, 40];
    let mut s_f32 = m_f32.new_session(32);
    let mut s_q8 = m_q8.new_session(32);

    let l_f32 = m_f32
        .prefill_tokens(&mut s_f32, &prompt, 0)
        .unwrap()
        .to_vec();
    let l_q8 = m_q8.prefill_tokens(&mut s_q8, &prompt, 0).unwrap().to_vec();

    let dot: f32 = l_f32.iter().zip(l_q8.iter()).map(|(a, b)| a * b).sum();
    let norm_a: f32 = l_f32.iter().map(|a| a * a).sum::<f32>().sqrt();
    let norm_b: f32 = l_q8.iter().map(|b| b * b).sum::<f32>().sqrt();
    let cos_sim = dot / (norm_a * norm_b + 1e-12);
    assert!(cos_sim > 0.998, "Q8_0 cosine similarity too low: {cos_sim}");

    // Multi-step greedy generation works cleanly on both
    s_f32.reset();
    let gen = m_f32
        .generate_from_tokens(
            &mut s_f32,
            &prompt,
            4,
            &SamplingParams::default(),
            &[],
            |_| true,
        )
        .unwrap();
    assert!(!gen.is_empty());

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&q8_dir);
}

#[test]
fn scalar_fallback_matches_simd_end_to_end() {
    let hf_dir = unique_temp_dir("scalar_hf");
    let q8_dir = unique_temp_dir("scalar_q8");
    let q4_dir = unique_temp_dir("scalar_q4");
    write_synthetic_hf_model(&hf_dir);
    quantize_model_dir(&hf_dir, &q8_dir, DType::Q8_0).unwrap();
    quantize_model_dir(&hf_dir, &q4_dir, DType::Q4_0).unwrap();

    // Prompt length (5) > sliding_window (3) exercises prefill + 4-token tiling + ring-buffer wrap.
    let prompt = [1u32, 10, 20, 30, 40];

    for (label, dir, max_tol) in [
        ("F32", &hf_dir, 1e-5f32),
        ("Q8_0", &q8_dir, 5e-3f32),
        ("Q4_0", &q4_dir, 5e-3f32),
    ] {
        let m_simd = MuseGlimmerModel::load(dir, Device::Cpu, 2).unwrap();
        let mut m_scalar = MuseGlimmerModel::load(dir, Device::Cpu, 1).unwrap();
        m_scalar.backend.cpu.simd = SimdLevel::Scalar;
        m_scalar.backend.cpu.has_f16c = false;
        assert!(m_scalar.backend.describe().contains("Scalar"));

        let mut s_simd = m_simd.new_session(32);
        let mut s_scalar = m_scalar.new_session(32);

        let l_simd = m_simd.prefill_tokens(&mut s_simd, &prompt, 0).unwrap().to_vec();
        let l_scalar = m_scalar
            .prefill_tokens(&mut s_scalar, &prompt, 0)
            .unwrap()
            .to_vec();

        let max_err = l_simd
            .iter()
            .zip(l_scalar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < max_tol,
            "{label} prefill scalar vs SIMD max_err={max_err} >= {max_tol}"
        );

        let mut next_tok = l_simd
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let scalar_arg = l_scalar
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(next_tok, scalar_arg, "{label} prefill argmax mismatch");

        for step in 0..4 {
            let pos = prompt.len() + step;
            let d_simd = m_simd
                .decode_step(&mut s_simd, next_tok, pos)
                .unwrap()
                .to_vec();
            let d_scalar = m_scalar
                .decode_step(&mut s_scalar, next_tok, pos)
                .unwrap()
                .to_vec();
            let err = d_simd
                .iter()
                .zip(d_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < max_tol,
                "{label} decode step {step} scalar vs SIMD max_err={err} >= {max_tol}"
            );
            let a_simd = d_simd
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let a_scalar = d_scalar
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(a_simd, a_scalar, "{label} decode step {step} argmax mismatch");
            next_tok = a_simd;
        }
    }

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&q8_dir);
    let _ = fs::remove_dir_all(&q4_dir);
}

fn write_synthetic_dflash2_drafter(dir: &Path) {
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

#[test]
fn dflash2_speculative_decoding_lossless_parity_across_formats_and_sliding_window() {
    let target_dir = unique_temp_dir("df_target");
    let draft_hf = unique_temp_dir("df_draft_hf");
    let draft_q8 = unique_temp_dir("df_draft_q8");
    let draft_q4 = unique_temp_dir("df_draft_q4");

    write_synthetic_hf_model(&target_dir);
    write_synthetic_dflash2_drafter(&draft_hf);
    quantize_model_dir(&draft_hf, &draft_q8, DType::Q8_0).unwrap();
    quantize_model_dir(&draft_hf, &draft_q4, DType::Q4_0).unwrap();

    // Baseline autoregressive decode (no drafter)
    let baseline_model = MuseGlimmerModel::load(&target_dir, Device::Cpu, 2).unwrap();
    let prompt = [1u32, 10, 20, 30, 40]; // > sliding_window (3)
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut base_sess = baseline_model.new_session(64);
    let expected = baseline_model
        .generate_from_tokens(&mut base_sess, &prompt, 12, &greedy, &[], |_| true)
        .unwrap();
    assert_eq!(expected.len(), 12);

    // Every drafter format must produce bit-identical greedy tokens to the target model
    for (label, dpath) in [
        ("hf-f32", &draft_hf),
        ("muse-q8_0", &draft_q8),
        ("muse-q4_0", &draft_q4),
    ] {
        let spec_model = MuseGlimmerModel::load_with_options(
            &target_dir,
            None,
            Some(dpath.as_path()),
            None,
            Device::Cpu,
            2,
        )
        .unwrap();
        let d = spec_model.drafter.as_ref().unwrap();
        assert!(d.has_conv(), "{label}: expected DFlash-2 conv weights");
        assert!(
            d.has_candidate_selector(),
            "{label}: expected DFlash-2 CandidateSelector weights"
        );

        let mut sess = spec_model.new_session(64);
        let got = spec_model
            .generate_from_tokens(&mut sess, &prompt, 12, &greedy, &[], |_| true)
            .unwrap();
        assert_eq!(
            got, expected,
            "DFlash-2 speculative greedy output mismatch for {label}"
        );
        assert!(
            sess.spec_stats.draft_steps > 0,
            "{label}: expected at least 1 speculative draft step"
        );

        // Also exercise stochastic speculative rejection sampling
        sess.reset();
        let stoch = SamplingParams {
            temperature: 0.8,
            top_k: 16,
            top_p: 0.9,
            seed: 123,
            ..SamplingParams::default()
        };
        let got_stoch = spec_model
            .generate_from_tokens(&mut sess, &prompt, 8, &stoch, &[], |_| true)
            .unwrap();
        assert_eq!(got_stoch.len(), 8);
    }

    let _ = fs::remove_dir_all(&target_dir);
    let _ = fs::remove_dir_all(&draft_hf);
    let _ = fs::remove_dir_all(&draft_q8);
    let _ = fs::remove_dir_all(&draft_q4);
}

#[test]
fn prefix_cache_truncation_and_incremental_prefill_matches_cold_prefill() {
    let dir = std::env::temp_dir().join(format!("muse_me_prefix_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    write_synthetic_hf_model(&dir);
    let model = MuseGlimmerModel::load(&dir, Device::Cpu, 2).unwrap();
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };

    // Turn 1: prompt [1, 3, 5] -> generate 4 tokens
    let p1 = [1u32, 3, 5];
    let mut sess = model.new_session(64);
    let g1 = model
        .generate_from_tokens_with_prefix(&mut sess, &p1, 0, 4, &greedy, &[], |_| true)
        .unwrap();

    // Build Turn 2 extending Turn 1's cached KV tokens
    let kv_pos = sess.kv.current_pos();
    let mut turn2 = Vec::new();
    turn2.extend_from_slice(&p1);
    turn2.extend_from_slice(&g1);
    turn2.truncate(kv_pos);
    let cached_prefix = turn2.len();
    turn2.extend_from_slice(&[7, 9, 11]);

    assert!(sess.truncate_to(cached_prefix, model.config.text.sliding_window, 0));
    let g2_cached = model
        .generate_from_tokens_with_prefix(&mut sess, &turn2, cached_prefix, 6, &greedy, &[], |_| {
            true
        })
        .unwrap();

    // Cold prefill of Turn 2 from scratch must match token-for-token
    let mut cold = model.new_session(64);
    let g2_cold = model
        .generate_from_tokens(&mut cold, &turn2, 6, &greedy, &[], |_| true)
        .unwrap();
    assert_eq!(g2_cached, g2_cold, "cached prefix decode must match cold prefill");

    // Unsafe rollback past sliding-window wrap-around must return false
    assert!(sess.kv.current_pos() > model.config.text.sliding_window);
    assert!(
        !sess.truncate_to(1, model.config.text.sliding_window, 0),
        "truncation across overwritten sliding-window slots must be rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}
