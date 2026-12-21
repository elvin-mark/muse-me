# CPU SIMD & CUDA Compute Kernels

## CPU Backend (`src/kernels/cpu.rs`, `simd_x86.rs`, `simd_arm.rs`)

- **Runtime SIMD Dispatch**: Detects `AVX-512 VNNI`, `AVX2 + FMA + F16C` on `x86_64`, `NEON + dotprod` / `NEON` on `aarch64`, and falls back cleanly to portable scalar kernels elsewhere.
- **Pre-Quantized Integer-SIMD Quantized GEMV/GEMM (`Q8_0`, `Q4_0`, `GGML Q8_0`, `GGML Q4_0`, `GGML Q4_K`)**:
  - Activations `x` are quantized **once per GEMM/GEMV** into thread-local `BlockQ8_0Act` (with precomputed `sum_q`) or `BlockQ8KAct` (with precomputed 32-element `bsums`) buffers, eliminating per-row `sum(x)` recomputation and shrinking activation cache footprint by ~4×.
  - **x86_64**: Uses unsigned×signed `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (AVX2) and `_mm512_dpbusd_epi32` (AVX-512 VNNI, 64 MACs/instruction) with a 64K-entry `f16` lookup table (`f16_to_f32_fast`).
  - **aarch64**: Uses `vdotq_s32` (`dotprod`) or overflow-free `vmull_s8` + `vmlal_s8` + `vpadalq_s16` NEON paths across all `.muse` and GGML quantized formats.
- **4-Row Unrolled Decode & Tiled Prefill**: Processes 4 output rows simultaneously for all quantized and dense (`F32`, `BF16`, `F16`) formats on both `x86_64` and `aarch64`, cutting activation L1/L2 traffic by 4×.
- **Hybrid Spin-Wait Thread Pool (`src/threadpool.rs`)**: Lock-free atomic generation counter with bounded spinning between back-to-back GEMMs (sub-microsecond wakeup) and clean `Condvar` parking when idle.
- **Parallelized Non-GEMM Ops & Zero-Alloc Hot Loop**: Pre-resolved O(1) `TensorHandle`s, parallelized GQA heads, SwiGLU, sigmoid gate, and `logit_softcap`; `madvise` (`MADV_WILLNEED` + Linux `MADV_HUGEPAGE`) on `mmap`; pre-`exp()` top-k sampling.

## CUDA Backend (`cuda/muse_kernels.cu`, `src/kernels/cuda.rs`, `build.rs`)

Compiled conditionally with `--features cuda` via `build.rs` (`nvcc -O3 --use_fast_math -std=c++17`), auto-detecting local GPU compute capability via `nvidia-smi` or emitting a portable multi-arch fatbin (`sm_75`, `sm_80`, `sm_86`, `sm_89`, PTX):

- **Templated Coalesced Vectorized GEMV & Multi-Token Prefill GEMM**:
  - Compile-time specialized per `DType` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `GGML Q8_0`, `GGML Q4_0`, `GGML Q4_K`) with zero inner-loop dtype branching.
  - **`Q4_K`**: 32 lanes read `qs[128]` as 32× `uint32_t` in a single coalesced 128-byte cache-line transaction, unpacking 8 nibbles per lane against two `float4` activation loads.
  - **Multi-warp split-K** (`4` warps/row) automatically engages for small-`N` projections (`n <= 512`, such as `k_proj`/`v_proj`) to saturate SMs across GPUs of any size.
  - **Prefill (`m > 1`)** processes `BM = 4` tokens per thread simultaneously in registers, reusing every unpacked weight 4×.
- **Full GPU-Resident Decoder Forward Pass**:
  - Keeps activations, 1D norm weights, and per-session hybrid sliding-window/full `GpuKvCache` resident in VRAM.
  - Executes `rmsnorm`, `gemm`, NeoX & interleaved `rope`, multi-warp FlashDecoding-style `gqa_causal`, `kv_store`, `sigmoid_gate`, `swiglu`, fused `rmsnorm_add`, and `logit_softcap` asynchronously on GPU — reducing host transfers from 417 sync round-trips/token down to **1 H2D + 1 D2H per token**.
- **Automatic VRAM-Budgeted Layer Placement**:
  - Queries `cudaMemGetInfo` at load time, pre-uploads whole decoder layers (`0..n_gpu_layers`) and `lm_head` within free VRAM headroom, and falls back cleanly to the CPU backend for any tail layers that exceed VRAM without evicting cached GPU weights.

### Building & Running on Any CUDA Machine

```bash
# Auto-detects local GPU arch via nvidia-smi (or builds portable sm_75..sm_89 fatbin);
# optionally override with CUDA_ARCH=sm_89, sm_80, sm_75, etc.
cargo build --release --features cuda

./target/release/muse-me run --model /path/to/model --device cuda:0 --prompt "Hello!"
```
