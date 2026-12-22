# Change: Server KV Prefix Caching

## Why
Interactive multi-turn conversations in `muse-me repl` already reuse a single `InferenceSession` KV cache across turns, but `muse-me serve` currently allocates a fresh `InferenceSession` on every `/v1/chat/completions` and `/v1/completions` request. As a result, repeated system prompts and multi-turn chat histories are re-prefilled from token 0 on every HTTP request.

## What Changes
- Add a thread-safe server-side KV prefix cache (`PrefixCache`) storing the most recent `InferenceSession` and the exact token IDs populated in its KV cache.
- Add lossless `InferenceSession::truncate_to(new_pos, target_sw, draft_sw) -> bool` supporting CPU `KvCache`, CUDA `GpuKvCache`, and DFlash-2 `DFlashSession` (with exact sliding-window ring-buffer safety checks).
- On text-only `/v1/chat/completions` and `/v1/completions` requests, compute the longest common token prefix (`lcp`) with the cached session, reuse the KV cache when safe (prefilling only `prompt_ids[reuse_len..]`), and update the cache after generation completes.
- Report `prompt_tokens_details.cached_tokens` in OpenAI completion/chat usage responses and `"prefix_cache": true` in `GET /health`.
- Add Rust unit/integration tests and dummy-model HTTP server parity tests verifying both cache hits (`cached_tokens > 0`) and 100% lossless greedy parity vs. cold prefill.

## Impact
- Affected specs: `openspec/specs/inference-engine/spec.md`
- Affected code: `src/model/kv_cache.rs`, `src/model/dflash.rs`, `src/model/mod.rs`, `src/kernels/cuda.rs`, `src/server.rs`, `tests/integration_engine.rs`, `scripts/verify_suites/dflash_suite.py`, `docs/api_and_cli.md`
