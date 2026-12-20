# Proposal: Zero-Dependency GGUF v2/v3 Model Support

## Why

Pre-quantized community and llama.cpp checkpoints are overwhelmingly distributed in GGUF (`.gguf`) format. Supporting GGUF natively via zero-copy `mmap`—including GGML's native `Q8_0` (f16 scale), `Q4_0` (f16 scale, split-half nibbles), and `Q4_K` block formats, embedded GGUF hyperparameters, embedded BPE tokenizer metadata, and llama.cpp tensor name mapping—lets users run standalone `.gguf` files (and paired `mmproj*.gguf` vision files) directly with zero conversion.

## What Changes

- Add zero-copy GGML quantized dtypes (`GgmlQ8_0`, `GgmlQ4_0`, `GgmlQ4K`) to `src/tensor.rs` with scalar, x86_64 `AVX2+FMA`, and CUDA (`cuda/muse_kernels.cu`) dot-product / GEMM kernels.
- Implement a pure-Rust GGUF v2/v3 parser (`src/gguf.rs`) extracting metadata KV pairs, tensor directory, llama.cpp-to-Muse-Glimmer tensor name aliases, `MuseGlimmerConfig` from GGUF metadata, and `Tokenizer` from `tokenizer.ggml.*`.
- Extend `SafetensorsStore::open` and `MuseGlimmerModel::load` to transparently accept a single `.gguf` file or a directory containing `*.gguf` shards (including `mmproj*.gguf`) with zero external dependencies.
- Extend `scripts/cross_verify.py` to export standalone `.gguf` v3 files (with GGML `Q8_0` and `Q4_0` blocks, llama.cpp tensor names, and embedded metadata/tokenizer) and cross-verify text, vision, multimodal, and CLI execution against official HuggingFace `transformers`.
- Update project documentation (`README.md`, `docs/architecture.md`, `docs/kernels.md`, `docs/api_and_cli.md`, `docs/verification.md`).

## Impact

- New `src/gguf.rs` module.
- Extended `DType` in `src/tensor.rs`, kernels in `src/kernels/` & `cuda/muse_kernels.cu`, loader in `src/safetensors.rs` & `src/model/mod.rs`.
- Extended `scripts/cross_verify.py` and docs.
