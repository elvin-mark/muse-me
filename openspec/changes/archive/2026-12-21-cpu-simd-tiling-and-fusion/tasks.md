# Tasks: Portable CPU Quantized GEMM Tiling, F16C/Zero-LUT Scale Decode, & Projection Fusion

- [x] Replace 256 KB `OnceLock` LUT in `f16_to_f32_fast` with zero-memory branchless ALU decode and add fast `u32` `unpack_q4_k_scales_mins` helper in `src/tensor.rs`
- [x] Add lock-free dynamic work-stealing `ThreadPool::parallel_for_chunks` in `src/threadpool.rs` with unit tests
- [x] Implement fused zero-reduction-in-loop 4-row GEMV and 4×4 multi-token tiled prefill GEMM (`Q4_K`, `Q8_0`, `Q4_0`) with hardware `F16C`, AVX-512 VNNI, AVX2+FMA, and software prefetching in `src/kernels/simd_x86.rs`
- [x] Implement fused zero-reduction-in-loop 4-row GEMV and 4×4 multi-token tiled prefill GEMM (`Q4_K`, `Q8_0`, `Q4_0`) and NEON activation quantization in `src/kernels/simd_arm.rs`
- [x] Wire 4×4 tiled prefill, dynamic chunking, SIMD activation quantization, and `CpuBackend::gemm_multi` in `src/kernels/cpu.rs` and `src/model/decoder.rs`
- [x] Verify with `cargo test`, `cargo clippy --all-targets -- -D warnings`, `rustc --cfg 'feature="cuda"'` syntax check, and full `scripts/cross_verify.py` (all 8 suites including standalone `Q4_K` GGUF)
