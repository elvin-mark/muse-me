# Technical Design: Q8_0 & Q4_0 Quantization

## 1. `.muse` Binary Checkpoint Format

A simple, self-contained, zero-copy mmap-friendly binary format:

```
[0..8]   Magic: b"MUSEBIN1"
[8..16]  u64 LE: JSON header length (H)
[16..16+H] UTF-8 JSON tensor table:
         { "tensor.name": { "dtype": "Q8_0"|"Q4_0"|"F32"|"F16"|"BF16",
                            "shape": [d0, d1, ...],
                            "data_offsets": [start, end] }, ... }
[pad to 64-byte alignment]
[data_base..] 64-byte-aligned raw tensor payloads
```

- Mirrors the simplicity of safetensors (reusing our existing zero-dep JSON parser + POSIX `mmap`) while natively supporting `Q8_0` and `Q4_0` dtypes and 64-byte payload alignment for SIMD loads.
- `WeightStore::open(dir)` checks for `model.muse` (or any `*.muse` file) first, and falls back to `*.safetensors` if none is present.

## 2. Quantization Policy (`muse-me quantize`)

- **Quantized to `Q8_0` or `Q4_0`**: 2D tensors whose inner dimension (`shape[1]`) is a multiple of 32 and are not `position_embedding_table` (or small `< 1024`-element tensors) — covering all attention Q/K/V/Gate/O projections, MLP gate/up/down projections, vision Q/K/V/proj/fc1/fc2, vision adapter/projection, `embed_tokens`, and `lm_head`.
- **Kept in `F32`**: All 1D tensors (norms, biases), `position_embedding_table` (used for bilinear interpolation), and any 2D tensor whose `shape[1] % 32 != 0` (e.g., vision `patch_embedding` when `patch_dim` is not divisible by 32).
- Quantization is performed row-by-row in parallel across the thread pool, writing each block (`BlockQ8_0`: 36 bytes / 32 weights, `BlockQ4_0`: 20 bytes / 32 weights) directly to `model.muse`.

## 3. SIMD & CUDA Kernels

- **x86_64 `AVX2+FMA`**:
  - `dot_q8_0_avx2`: loads 32 `i8` weights per block, widens 8 at a time via `_mm256_cvtepi8_epi32` + `_mm256_cvtepi32_ps`, accumulates 4x8 `f32` FMA products, multiplies the block sum by `scale`.
  - `dot_q4_0_avx2`: loads 16 packed bytes per block, unpacks low/high nibbles (`lo = (b & 0x0F) - 8`, `hi = (b >> 4) - 8`), widens to `f32`, and accumulates FMA products per block scaled by `scale`.
- **AArch64 `NEON`**: vectorized 32-element block dot products for `Q8_0` and `Q4_0`.
- **CUDA (`cuda/muse_kernels.cu`)**:
  - `kernel_gemv_q8_0` / `kernel_gemv_q4_0` (or unified block-aware `load_weight` / warp-reduced block loop) so both `m == 1` GEMV and `m > 1` GEMM work seamlessly on `Q8_0` and `Q4_0` device tensors.
