# Technical Design: High-Throughput CPU & CUDA Inference Optimization

## 1. CPU Quantized Integer SIMD Pipeline

### 1.1 Per-GEMV Activation Quantization (`src/tensor.rs`)
Before dispatching rows across the thread pool, `CpuBackend::gemm` quantizes the FP32 activation matrix `x[m, k]` once per call into compact integer blocks:
- **`BlockQ8_0Act`** (for `Q8_0`, `Q4_0`, `GgmlQ8_0`, `GgmlQ4_0`, 32 elements/block):
  - `scale: f32` (`amax / 127.0`), `sum_q: i32` ($\sum_{i=0}^{31} q_i$), `qs: [i8; 32]`.
  - For 4-bit symmetric weights $w_i = d_w (n_i - 8)$ with unsigned nibble $n_i \in [0, 15]$:
    $$\sum_{i=0}^{31} w_i x_i = d_w \cdot d_x \cdot \left(\sum_{i=0}^{31} n_i q_i - 8 \cdot \text{sum\_q}\right)$$
    This maps directly onto unsigned×signed SIMD dot-product instructions (`_mm256_maddubs_epi16`, `_mm512_dpbusd_epi32`) with zero `-8` subtraction inside the inner loop.
  - For 8-bit weights (`Q8_0`/`GgmlQ8_0`): uses signed×signed products (`_mm256_sign_epi8` + `_mm256_maddubs_epi16` on AVX2; `vdotq_s32` / `vmull_s8` on NEON).
- **`BlockQ8KAct`** (for `GgmlQ4K`, 256 elements/super-block):
  - `scale: f32` (`amax / 127.0`), `bsums: [i16; 8]` (precomputed 32-element sums of `qs`), `qs: [i8; 256]`.
  - For each 64-element chunk (two 32-element sub-blocks $2c, 2c+1$):
    $$\text{acc} += d \cdot d_x \cdot (sc_0 \cdot \text{dot}(n_{\text{lo}}, q_0) + sc_1 \cdot \text{dot}(n_{\text{hi}}, q_1)) - d_{\min} \cdot d_x \cdot (m_0 \cdot \text{bsums}[2c] + m_1 \cdot \text{bsums}[2c+1])$$
  - Eliminates per-row `xsum` recomputation across all output rows and shrinks activation cache footprint by ~4×.
- **Fast `f16` decoding**: 65,536-entry `OnceLock`-initialized lookup table (256 KB) or hardware `F16C` avoids branchy software bit decoding in inner loops.

### 1.2 Multi-Row Unrolled Decode & Tiled Prefill (`src/kernels/cpu.rs`, `simd_x86.rs`, `simd_arm.rs`)
- **x86_64**: Runtime dispatch detects `AVX-512F + AVX-512BW + AVX-512VNNI` and `AVX2 + FMA + F16C`. Implements 4-row unrolled GEMV (`gemv_4rows_*`) for `Q4_K`, `GgmlQ4_0`, `GgmlQ8_0`, `Q4_0`, `Q8_0`, `BF16`, `F32`, plus 4-token × 4-row prefill tiling when `m >= 4`.
- **aarch64**: Runtime dispatch detects NEON and `dotprod` (`std::arch::is_aarch64_feature_detected!("dotprod")`). Implements NEON (`vdotq_s32` when available, `vmull_s8`+`vpadalq_s16` fallback) 4-row unrolled GEMV and prefill kernels for all quantized and dense formats.

### 1.3 Spin-Wait ThreadPool, Zero-Alloc Decoder & `madvise`
- **`ThreadPool`** (`src/threadpool.rs`): Lock-free atomic `generation` + `completed` counters with bounded spin-wait (~40,000 `spin_loop` hints) before parking workers on `Condvar`. Zero mutex contention during active inference, zero idle CPU when paused.
- **`TextDecoder`** (`src/model/decoder.rs`): Pre-resolves layer weight views/names once at load; parallelizes CPU GQA attention heads, SwiGLU, sigmoid gate, and `logit_softcap` across the thread pool.
- **`MmapFile`** (`src/mmap.rs`): Issues POSIX `madvise` (`MADV_WILLNEED` + Linux `MADV_HUGEPAGE`) on mapped weight files.
- **`sample_token`** (`src/model/sampler.rs`): Selects `top_k` on raw logits before exponentiation, avoiding `vocab_size` `exp()` calls and multi-MB temporary allocations.

---

## 2. Architecture-Agnostic Full GPU-Resident CUDA Pipeline

### 2.1 Vectorized Coalesced Block-Wise Quantized GEMV & Prefill GEMM (`cuda/muse_kernels.cu`)
- **Template specialization per `DType`**: Eliminates inner-loop runtime `if/else if` branching.
- **`Q4_K` decode GEMV**:
  - Each warp (32 lanes) processes one 256-element super-block (144 bytes) per iteration.
  - All 32 lanes read `qs[128]` as 32× `uint32_t` — **1 single coalesced 128-byte cache-line transaction**.
  - `d`, `dmin`, and `scales[12]` (16 bytes) are loaded once and decoded per chunk; each lane unpacks its 4 low nibbles + 4 high nibbles and multiplies against two aligned `float4` loads of `x`, accumulating with `fmaf`.
  - Uses multi-row-per-block (`8` warps/block) for large `n`, and **multi-warp split-K (`4` warps per row)** when `n <= 512` (such as `k_proj`/`v_proj` where `n = 256`) so all SMs remain saturated across GPUs of any SM count (T4, L4, A100, H100).
- **`GgmlQ4_0`, `GgmlQ8_0`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32` decode GEMV**:
  - Alignment-safe coalesced vectorized loads (`uint16_t` for 18B/34B GGML blocks, `uint32_t`/`float4` for 4B/16B-aligned blocks), decoding each block's scale once per block rather than once per element.
- **Register-tiled prefill GEMM (`m > 1`)**:
  - Processes `BM = 4` tokens per thread simultaneously in registers, reusing every unpacked weight value 4× across tokens with shared-memory `x` tiles.

### 2.2 Full GPU-Resident Decoder & Hybrid KV Cache (`src/kernels/cuda.rs`, `src/model/decoder.rs`)
- **Zero intermediate host transfers or syncs**:
  - `CudaDecoderState` holds persistent VRAM scratch buffers (`d_x`, `d_norm_x`, `d_q`, `d_k`, `d_v`, `d_attn_gate`, `d_attn_out`, `d_proj_out`, `d_mlp_gate`, `d_mlp_up`, `d_mlp_down`, `d_logits`) and GPU-resident 1D layer norm weights.
  - `GpuKvCache` (owned per `InferenceSession` on CUDA) keeps per-layer K/V buffers in VRAM (`sliding_window` ring buffers for local layers, dynamically growing buffers for global layers).
  - Wires all layer ops on a single CUDA stream: `rmsnorm` (weightless/standard/centered + fused scale), `gemm`, NeoX & interleaved `rope`, `gqa_causal` (prefill reading prior cache + current batch before ring-buffer update, and multi-warp FlashDecoding-style decode), `sigmoid_gate`, `swiglu`, fused `rmsnorm_add`, and `logit_softcap`.
  - Transfers only `[seq_len, h]` input embeddings H2D once and `[vocab_size]` logits D2H once per step (1 sync total instead of 417).
- **Automatic VRAM-budgeted layer placement**:
  - Uses `cudaMemGetInfo` to pre-upload as many whole decoder layers (`0..n_gpu_layers`) and `lm_head` as fit comfortably in free VRAM (leaving headroom for KV cache and workspace).
  - Never calls `st.weights.clear()`. If a model is larger than VRAM, layers `0..n_gpu_layers` stay permanently resident on GPU, `d_x` is copied to host once at layer `n_gpu_layers`, and the remaining tail layers execute cleanly on the fast CPU backend (and `lm_head` falls back cleanly if uncached).
- **Portable CUDA build (`build.rs`)**:
  - When `CUDA_ARCH` is unset, auto-detects local GPU compute capability via `nvidia-smi` or builds a portable multi-arch fatbin (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `compute_90`) so binaries run across Turing, Ampere, Ada, and Hopper GPUs without manual flags.
- **Separate prefill/decode metrics (`src/cli.rs`)**:
  - Reports prefill time/tok/s separately from autoregressive decode tok/s so benchmark output accurately reflects generation throughput.
