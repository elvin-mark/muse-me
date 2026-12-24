//! KV prefix cache truncation and incremental prefill integration tests.

mod common;

use std::fs;

use muse_me::kernels::Device;
use muse_me::model::sampler::SamplingParams;
use muse_me::model::MuseGlimmerModel;

use common::write_synthetic_hf_model;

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
