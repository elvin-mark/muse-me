# Proposal: CUDA `__dp4a` Quantized GEMV, Shared-Memory Activation Caching, Kernel Fusion & CUDA Graphs

## Why

After our first optimization pass, CPU inference reached ~2.5 tok/s (5× faster) and CUDA GPU inference reached ~10 tok/s (4× faster) on Muse-Glimmer-1.5-30B Q4, but GPU decode still trails `llama.cpp` (~30 tok/s) by ~3× due to four remaining GPU bottlenecks:

1. **FP32 dequant (`I2F`/`H2F`) inside quantized GEMV**: Every nibble and scale is cast to `float` on every row, executing ~60 instructions per 8 `Q4_K` weights instead of integer `__dp4a` dot products, while streaming FP32 activations (`26–80 KB`) that overflow L1 cache.
2. **Redundant L2 traffic for `x` & low memory-level parallelism**: Every warp reloads `x` independently from L2 (532 MB per `mlp.down_proj`, 5.4 GB per `lm_head`) and processes 1 row per warp with 32-bit loads instead of 64-bit `uint2` / 128-bit `uint4` loads across 2 rows per warp.
3. **1,043 host kernel launches per token without CUDA Graphs**: Enqueuing 20 kernels × 52 layers + 3 final ops per token adds ~15–25 ms/token of dispatch overhead on virtualized GPU hosts (such as Colab).
4. **Unfused layer ops, FP64 RoPE, and pageable H2D/D2H copies**: Separate `q/k/v/gate`, `mlp.gate/up`, `q_norm/k_norm/rope/kv_store` launches, FP64 `pow`/`sin`/`cos` in RoPE, and synchronous pageable `cudaMemcpy` calls.

## What Changes

- **Device-side `BlockQ8_1` (`40B / 32 elems`, FP32 `d` & `s` + 32× `i8`) + `__dp4a` decode GEMV** (`cuda/muse_kernels.cu`, `cuda/muse_kernels.h`):
  - Dedicated non-blocking `cudaStream_t` and pinned host staging buffers (`cudaHostAlloc`).
  - Cooperative `__shared__` memory caching of `BlockQ8_1` activations per threadblock (eliminating L2 `x` traffic), 2-rows-per-warp unrolling for higher MLP, 64-bit `uint2` / 128-bit `uint4` coalesced weight loads with `__restrict__`/`__ldg()`, and `__dp4a` integer dot products across `Q4_K`, `GGML_Q4_0`, `Q4_0`, `GGML_Q8_0`, and `Q8_0`.
- **Fused decode kernels** (`cuda/muse_kernels.cu`):
  - `rmsnorm_q8_1`, `sigmoid_gate_q8_1`, and `swiglu_q8_1` fuse FP32 output + `BlockQ8_1` quantization in a single warp-reduced pass (zero extra quantization launches).
  - Multi-output fused `gemv_qkvg_q8_1` (Q+K+V+Gate in 1 launch) and `gemv_pair_q8_1` (MLP gate+up in 1 launch) when dtypes match.
  - Fused `qknorm_rope_kvstore_decode` combining Q-norm, K-norm, FP32 `powf`/`__sincosf` NeoX/interleaved RoPE, and KV-cache store in 1 launch (reading position from device-side `d_pos`).
- **CUDA Graph capture & replay for decode (`seq_len == 1`)** (`cuda/muse_kernels.cu`, `src/kernels/cuda.rs`):
  - Captures the entire VRAM-resident decode step (all ~627 fused kernels across 52 layers + LM head + softcap) into a per-session `cudaGraphExec_t`, updating only `d_pos` and `d_x` asynchronously before a single `cudaGraphLaunch()`.
  - Automatically invalidates and re-captures if a full-attention KV cache buffer grows.
- **Verification**:
  - Verify CUDA C++ syntax/types (`clang++ -std=c++17 -Wall -Wextra`) and Rust `--features cuda` metadata build (`-D warnings`).
  - Run full `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `python3 scripts/cross_verify.py` across all 8 suites on dummy models.

## Impact

- `cuda/muse_kernels.h`, `cuda/muse_kernels.cu`, `src/kernels/cuda.rs`, `docs/kernels.md`, `openspec/specs/inference-engine/spec.md`
