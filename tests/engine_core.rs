//! Core end-to-end safetensors, quantization, and SIMD/scalar parity integration tests.

mod common;

use std::fs;

use muse_me::core::tensor::DType;
use muse_me::formats::muse_format::quantize_model_dir;
use muse_me::kernels::cpu::SimdLevel;
use muse_me::kernels::Device;
use muse_me::model::sampler::SamplingParams;
use muse_me::model::MuseGlimmerModel;

use common::{unique_temp_dir, write_synthetic_hf_model};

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
