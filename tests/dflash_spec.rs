//! DFlash-2 speculative decoding lossless parity integration tests.

mod common;

use std::fs;

use muse_me::core::tensor::DType;
use muse_me::formats::muse_format::quantize_model_dir;
use muse_me::kernels::Device;
use muse_me::model::sampler::SamplingParams;
use muse_me::model::MuseGlimmerModel;

use common::{unique_temp_dir, write_synthetic_dflash2_drafter, write_synthetic_hf_model};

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

