# Proposal: Q8_0 and Q4_0 Quantization Support

## Why

At 30B parameters, BF16 weights require ~60 GB of memory and memory bandwidth. Adding native `Q8_0` (~31 GB) and `Q4_0` (~17 GB) block quantization with SIMD and CUDA dequantizing GEMV/GEMM kernels enables running `Muse-Glimmer-1.5-30B` on consumer workstations and smaller GPUs with up to 4x lower memory footprint and higher decode throughput.

## What Changes

- Define a compact, zero-copy mmap-able `.muse` binary checkpoint format storing 64-byte-aligned quantized (`Q8_0`, `Q4_0`) and dense (`F32`, `F16`, `BF16`) tensors alongside HuggingFace `config.json` and `tokenizer.json`.
- Add a `muse-me quantize --input <HF_DIR> --output <OUT_DIR> --dtype q8_0|q4_0` CLI subcommand that quantizes eligible 2D projection/embedding weights (keeping 1D norms/biases and non-32-divisible tensors in `F32`) and copies `config.json` and `tokenizer.json`.
- Extend weight loading (`WeightStore`) to transparently load either HuggingFace `*.safetensors` or `model.muse` checkpoints.
- Implement optimized `Q8_0` and `Q4_0` dot-product / 4-row GEMV kernels for x86_64 `AVX2+FMA`, AArch64 `NEON`, and CUDA (`cuda/muse_kernels.cu`).
- Extend `scripts/cross_verify.py` to quantize a synthetic Muse-Glimmer model to both `Q8_0` and `Q4_0` and cross-validate text, vision, and multimodal outputs against official HuggingFace `transformers`.
- Update project documentation (`README.md`, `docs/architecture.md`, `docs/kernels.md`, `docs/api_and_cli.md`, `docs/verification.md`).

## Impact

- New `src/muse_format.rs` module and unified `WeightStore` in `src/safetensors.rs` (or `src/weights.rs`).
- New SIMD/CUDA `Q8_0`/`Q4_0` kernels in `src/kernels/` and `cuda/muse_kernels.cu`.
- New `muse-me quantize` subcommand in `src/cli.rs`.
- Extended `scripts/cross_verify.py` and docs.
