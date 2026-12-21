# Tasks: High-Throughput CPU & CUDA Inference Optimization

- [x] 1.1 Add `BlockQ8_0Act`, `BlockQ8KAct` activation quantization, and fast `f16` lookup conversion in `src/tensor.rs`
- [x] 1.2 Implement 4-row unrolled integer-SIMD quantized GEMV & tiled prefill GEMM in `src/kernels/simd_x86.rs` (AVX2+FMA / AVX-512 VNNI), `src/kernels/simd_arm.rs` (NEON / dotprod), and `src/kernels/cpu.rs`
- [x] 1.3 Upgrade `src/threadpool.rs` to hybrid atomic spin-wait + condvar barrier, add `madvise` to `src/mmap.rs`, optimize `src/model/sampler.rs`, pre-resolve layer weights & parallelize non-GEMM CPU ops in `src/model/decoder.rs`
- [x] 1.4 Rewrite `cuda/muse_kernels.cu` & `cuda/muse_kernels.h` with templated coalesced vectorized GEMV (split-K for small `N`), register-tiled prefill GEMM, NeoX/interleaved RoPE, GPU hybrid KV cache + causal GQA prefill/decode, and fused `rmsnorm_add`
- [x] 1.5 Wire full GPU-resident forward pass and VRAM-budgeted layer pre-upload (with clean hybrid CPU tail fallback) in `src/kernels/cuda.rs`, `src/model/decoder.rs`, `src/model/mod.rs`, and portable multi-arch build in `build.rs`
- [x] 1.6 Separate prefill vs. decode timing in `src/cli.rs`
- [x] 1.7 Extend unit tests and `scripts/cross_verify.py` (including standalone `Q4_K` GGUF suite), run `cargo test`, `cargo clippy`, and `python3 scripts/cross_verify.py`
- [x] 1.8 Update docs (`README.md`, `docs/kernels.md`), sync main spec, and archive OpenSpec change
