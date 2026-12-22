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

- **`BlockQ8_1` + `__shared__`-Cached `__dp4a` 2-Row-Per-Warp Decode GEMV**:
  - Device-side `BlockQ8_1` (`40B / 32 elems`, FP32 `d` & `s` + 8B-aligned `qs[32]`) is cooperatively loaded once per threadblock into `__shared__` memory (eliminating L2 activation bandwidth) and processed 2 rows per warp via `__dp4a` across `Q4_K` (`uint4` header + `uint2` 64-bit coalesced weight loads, zero `I2F` on weights), `GGML Q4_0`, `Q4_0`, `GGML Q8_0`, and `Q8_0`.
  - Dense weights (`F32`, `F16`, `BF16`) use exact FP32-activation vectorized GEMV with split-K for small-`N` projections; prefill (`m > 1`) uses `BM = 4` register-tiled GEMM reusing every unpacked weight 4×.
- **Fused Decode Kernels (12 launches/layer)**:
  - `rmsnorm_q8_1`, `sigmoid_gate_q8_1`, and `swiglu_q8_1` fuse elementwise math + warp-level `BlockQ8_1` quantization in a single pass.
  - Multi-output `gemv_qkvg_q8_1` (`Q+K+V+Gate`) and `gemv_pair_q8_1` (`MLP gate+up`) share one `__shared__` `BlockQ8_1` load across projections when quantized dtypes match.
  - Fused `qknorm_rope_kvstore_decode` combines Q-norm, K-norm, FP32 `powf`/`__sincosf` NeoX/interleaved RoPE, and KV-cache write in a single kernel reading `*d_pos`.
- **CUDA Graph Capture & Replay on Non-Blocking Stream + Pinned I/O**:
  - Executes on a dedicated non-blocking `cudaStream_t` with `cudaHostAlloc` pinned staging buffers.
  - Captures the entire VRAM-resident decode step (`seq_len == 1`) into a per-session `cudaGraphExec_t` (re-capturing transparently if a full-attention KV cache grows), collapsing 600+ per-token kernel launches into **1 `cudaGraphLaunch()`** with async `d_x`/`d_pos` H2D and single `d_logits` D2H.
- **Automatic VRAM-Budgeted Layer Placement**:
  - Queries `cudaMemGetInfo` at load time, pre-uploads whole decoder layers (`0..n_gpu_layers`) and `lm_head` within free VRAM headroom, and falls back cleanly to the CPU backend for any tail layers that exceed VRAM without evicting cached GPU weights.
- **DFlash / DFlash-2 GPU Speculative Decoding Kernels**:
  - `muse_cuda_gqa_dflash`: online-softmax block-parallel GQA kernel attending over persistent target context KV cache + bidirectional current block KV.
  - `muse_cuda_dflash_grouped_conv`: causal dynamic grouped depthwise convolution kernel for DFlash-2's `attn_conv` and `mlp_conv` layers.
  - Full VRAM-resident drafter execution (`prepare_dflash` / `forward_dflash`) alongside GPU hidden-state tapping, multi-token verification logits, and `GpuKvCache` sliding-window rollback snapshots.

### Building & Running on Any CUDA Machine

```bash
# Auto-detects local GPU arch via nvidia-smi (or builds portable sm_75..sm_89 fatbin);
# optionally override with CUDA_ARCH=sm_89, sm_80, sm_75, etc.
cargo build --release --features cuda

./target/release/muse-me run --model /path/to/model --device cuda:0 --prompt "Hello!"
```
