# Tasks: Server KV Prefix Caching

- [x] 1. Add `truncate_to` support to `KvCache`, `GpuKvCache`, `DFlashKvCache`, `GpuDFlashKvCache`, `DFlashSession`, and `InferenceSession` with sliding-window ring-buffer safety checks.
- [x] 2. Add `generate_from_tokens_with_prefix` (or prefix-aware prefill + decode) on `MuseGlimmerModel` that reuses cached KV prefix and skips redundant prefill when `reuse_len == prompt_ids.len()`.
- [x] 3. Wire thread-safe `PrefixCache` into `src/server.rs` for `/v1/chat/completions` and `/v1/completions`, reporting `prompt_tokens_details.cached_tokens` and `/health` `"prefix_cache": true`.
- [x] 4. Add Rust unit/integration tests and dummy-model multi-turn server tests verifying `cached_tokens > 0` and lossless greedy parity (plain + DFlash-2).
- [x] 5. Update `docs/api_and_cli.md`, sync and archive OpenSpec, run full tests + clippy + CUDA check + cross-verification, commit and push.
