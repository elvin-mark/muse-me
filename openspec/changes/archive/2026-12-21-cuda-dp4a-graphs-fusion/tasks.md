# Tasks: CUDA `__dp4a` GEMV, Shared-Memory Caching, Fusion & CUDA Graphs

- [x] 2.1 Add dedicated non-blocking `cudaStream_t`, pinned host memory helpers, and CUDA Graph capture/launch/destroy C FFI in `cuda/muse_kernels.h` & `cuda/muse_kernels.cu`
- [x] 2.2 Implement `BlockQ8_1` (`40B/32 elems`), fused `rmsnorm_q8_1`, `sigmoid_gate_q8_1`, `swiglu_q8_1`, and `__shared__`-cached 2-row-per-warp `__dp4a` GEMV (`Q4_K`, `GGML_Q4_0`, `Q4_0`, `GGML_Q8_0`, `Q8_0`) plus fused multi-output `gemv_qkvg_q8_1` & `gemv_pair_q8_1`
- [x] 2.3 Implement fused `qknorm_rope_kvstore_decode` (FP32 `powf`/`__sincosf`, device-side `d_pos`) and `gqa_decode_dpos` for static-grid CUDA Graph decode
- [x] 2.4 Wire stream execution, pinned staging, fused decode path, and per-session `CudaGraphExec` capture/replay/invalidation in `src/kernels/cuda.rs`
- [x] 2.5 Syntax/type-check CUDA C++ (`clang++`) and Rust `--features cuda` (`rustc --emit=metadata -D warnings`), run `cargo test`, `cargo clippy`, and `python3 scripts/cross_verify.py`
- [x] 2.6 Update `docs/kernels.md`, sync `openspec/specs/inference-engine/spec.md`, archive OpenSpec change, commit, and push
