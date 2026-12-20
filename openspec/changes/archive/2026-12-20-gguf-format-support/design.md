# Technical Design: GGUF v2/v3 Support

## 1. GGML Block Formats (`src/tensor.rs`)

GGML's quantized block layouts differ from our internal `f32`-scale blocks:
- **`GgmlQ8_0`** (`ggml_type = 8`, 34 bytes / 32 elements): `f16 d` (2B LE) + `[i8; 32]` (32B). Value `i`: `f16_to_f32(d) * qs[i]`.
- **`GgmlQ4_0`** (`ggml_type = 2`, 18 bytes / 32 elements): `f16 d` (2B LE) + `[u8; 16]` (16B). **Split-half nibble layout**:
  - `qs[j] & 0x0F` -> element `j` (`0..16`), minus 8
  - `qs[j] >> 4` -> element `j + 16` (`16..32`), minus 8
- **`GgmlQ4K`** (`ggml_type = 12`, 144 bytes / 256 elements): `f16 d` (2B) + `f16 dmin` (2B) + `scales[12]` (12B packed 6-bit scales & mins for 8 sub-blocks of 32) + `qs[128]` (128B 4-bit quants in 4 chunks of 64 elements).

## 2. GGUF Parser (`src/gguf.rs`)

- Validates magic `b"GGUF"` and version `2 | 3`.
- Parses all GGUF metadata value types (integers, floats, bool, strings, nested arrays) into `GgufMeta`.
- Parses tensor info entries, reversing GGML's `[ne0, ne1, ...]` dimension order to row-major `[rows, cols]`.
- Aligns `data_base` to `general.alignment` (default 32 bytes).
- Maps llama.cpp tensor names (`token_embd.weight`, `blk.{l}.attn_q.weight`, `v.blk.{l}.*`, etc.) to canonical Muse-Glimmer keys alongside their raw GGUF names so both naming styles resolve transparently.
- Extracts `MuseGlimmerConfig` from GGUF metadata when no `config.json` is present, and `Tokenizer` from `tokenizer.ggml.tokens` / `tokenizer.ggml.merges` when no `tokenizer.json` is present.

## 3. SIMD & CUDA Kernels

- x86_64 `AVX2+FMA`: `dot_ggml_q8_0_avx2` and `dot_ggml_q4_0_avx2` (split-half nibble unpacking directly into 16 lower + 16 upper signed bytes without interleaving!).
- CUDA (`cuda/muse_kernels.cu`): `MUSE_DTYPE_GGML_Q8_0`, `MUSE_DTYPE_GGML_Q4_0`, and `MUSE_DTYPE_GGML_Q4_K` in `load_weight`.
