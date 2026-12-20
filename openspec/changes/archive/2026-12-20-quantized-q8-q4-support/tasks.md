# Tasks: Q8_0 and Q4_0 Quantization Support

- [x] 1.1 Implement `.muse` binary format reader/writer (`src/muse_format.rs`) and `WeightStore` unified loader
- [x] 1.2 Implement `muse-me quantize` CLI subcommand (`src/cli.rs`)
- [x] 1.3 Implement AVX2+FMA, NEON, and CUDA `Q8_0` and `Q4_0` kernels (`simd_x86.rs`, `simd_arm.rs`, `cpu.rs`, `cuda/muse_kernels.cu`)
- [x] 1.4 Extend `scripts/cross_verify.py` to quantize synthetic model to `Q8_0` and `Q4_0` and verify parity against official HuggingFace `transformers`
- [x] 1.5 Update docs, run `cargo fmt`, `cargo clippy`, `cargo test`, `cross_verify.py`, archive OpenSpec change, and commit
