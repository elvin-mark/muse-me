# Technical Design: CUDA `__dp4a` GEMV, Shared-Memory Caching, Fusion & CUDA Graphs

## 1. Device-Side `BlockQ8_1` Format & `__dp4a` Quantized GEMV

```cpp
struct alignas(8) BlockQ8_1 {
    float d;          // amax / 127.0f
    float s;          // d * sum(qs[0..31])
    int8_t qs[32];    // quantized activations in [-127, 127], 8-byte aligned
}; // 40 bytes per 32 elements
```

- **Why 40 bytes with FP32 `d, s`**: Full FP32 dynamic range prevents `f16` underflow/overflow on small synthetic models or outlier channels, guarantees 8-byte alignment of `qs` for `int2` loads, and still fits completely in 48 KB `__shared__` memory up to `k = 32,768` (`8.1 KB` for `h = 6,656`; `24.4 KB` for `inter = 19,968`).
- **Shared-memory activation broadcast**: Threadblocks (`blockDim = (32, 8)`) cooperatively load `x_q8` once into `extern __shared__ BlockQ8_1 sx[]` when `nb * 40 <= 32768`, eliminating L2 `x` bandwidth across all 8 warps.
- **2-rows-per-warp unrolling & vectorized `__dp4a`**:
  - **`Q4_K` (144B / 256 elems, 16B aligned)**: 16 lanes per super-block (2 super-blocks/warp). Each lane loads `uint4 hdr` (16B `d, dmin, scales[12]`) + `uint2 q8` (8B = 16 weights) via `__ldg()`, decodes 6-bit scales/mins via bit shifts (zero byte loads), and runs 4× `__dp4a` against `int2` slices of `sx[b*8 + 2*chunk]` and `sx[b*8 + 2*chunk + 1]`.
  - **`GGML_Q4_0` (18B), `Q4_0` (20B), `GGML_Q8_0` (34B), `Q8_0` (36B)**: 4 lanes per 32-element block (8 blocks/warp), alignment-safe loads (`uint16_t` pair combine for 2B-aligned GGML blocks, `uint32_t` for 4B-aligned internal blocks), 2× `__dp4a` per lane, and `s` bias term subtracted once per block (`-8.0f * xb.s`).
  - Dense weights (`F32`, `F16`, `BF16`) continue using the exact FP32-activation vectorized GEMV kernels (and prefill `m > 1` continues using the `BM = 4` register-tiled GEMM).

## 2. Fused Decode Kernels

1. **`kernel_rmsnorm_q8_1`**: Computes RMSNorm on `d_x`, writes optional FP32 `d_out_f32` (for dense weights) AND warp-quantized `BlockQ8_1` `d_out_q8` in one pass.
2. **`kernel_sigmoid_gate_q8_1`** & **`kernel_swiglu_q8_1`**: Fuse elementwise gating + `BlockQ8_1` quantization per 32-element warp block.
3. **`kernel_gemv_qkvg_q8_1`** & **`kernel_gemv_pair_q8_1`**: Multi-output grid launches sharing one `__shared__` `x_q8` load across Q/K/V/Gate (or MLP gate/up) when their quantized dtypes match.
4. **`kernel_qknorm_rope_kvstore_decode`**: Single launch (`grid = num_heads + num_kv_heads`, `block = 128`) performing Q-norm, K-norm, FP32 `powf`/`__sincosf` NeoX/interleaved RoPE reading `pos = *d_pos`, and writing the new K/V row into `d_k_cache[slot]` / `d_v_cache[slot]`.
5. **`kernel_gqa_decode_dpos`**: Reads `q_pos = *d_pos` from device memory and attends over `k_start..=q_pos` directly from `d_k_cache`/`d_v_cache` (4 warps per head with online-softmax merge).

## 3. Non-Blocking Stream, Pinned Staging & CUDA Graphs

- A dedicated non-blocking `cudaStream_t` (`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`) executes all kernels and async transfers, avoiding stream-0 serialization and enabling CUDA Graph capture (`cudaStreamCaptureModeThreadLocal`).
- Pinned host staging buffers (`cudaHostAlloc`) accelerate async H2D (`d_x`, `d_pos`) and D2H (`d_logits` / `d_x`).
- Each `GpuKvCache` owns an optional `CudaGraphExec` handle for `seq_len == 1` decode:
  - On first decode step (or after any full-layer KV cache growth), captures all GPU-resident layer ops + final norm/LM head/softcap into a graph and instantiates it.
  - Subsequent decode steps asynchronously update `d_x` and `d_pos` (`int32_t`), execute `cudaGraphLaunch()`, and copy `d_logits` D2H with a single `cudaStreamSynchronize()`.
