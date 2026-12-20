# Tasks: Zero-Dependency GGUF v2/v3 Support

- [x] 1.1 Add `GgmlQ8_0`, `GgmlQ4_0`, and `GgmlQ4K` to `src/tensor.rs` with decode and scalar/AVX2/CUDA kernels
- [x] 1.2 Implement zero-dependency GGUF v2/v3 parser, tensor name mapper, config extractor, and tokenizer extractor (`src/gguf.rs`)
- [x] 1.3 Integrate GGUF loading into `src/safetensors.rs`, `src/tokenizer.rs`, and `src/model/mod.rs`
- [x] 1.4 Cross-verify standalone `.gguf` (GGML `Q8_0` & `Q4_0`, llama.cpp names, embedded config/tokenizer) in `scripts/cross_verify.py`
- [x] 1.5 Update docs, run full test & clippy suite, archive OpenSpec change, and commit
