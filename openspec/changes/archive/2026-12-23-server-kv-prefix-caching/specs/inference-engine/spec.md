## ADDED Requirements

### Requirement: Server KV Prefix Caching
The HTTP inference server (`muse-me serve`) SHALL maintain a thread-safe KV prefix cache across text-only `/v1/chat/completions` and `/v1/completions` requests so that shared system prompts and multi-turn conversation histories are not re-prefilled from token 0.

#### Scenario: Multi-turn chat reuses cached KV prefix
- **WHEN** a client sends turn 1 to `/v1/chat/completions` and then sends turn 2 whose tokenized prompt extends turn 1's cached token sequence
- **THEN** the server SHALL reuse the cached `InferenceSession` KV cache (on CPU or CUDA, including DFlash-2 drafter context KV when enabled), prefill only the newly appended suffix tokens, report `usage.prompt_tokens_details.cached_tokens > 0`, and produce greedy output identical to a cold prefill from token 0.

#### Scenario: Sliding-window safety on prefix divergence
- **WHEN** an incoming request diverges from the cached token sequence at position `reuse_len < cached_len`
- **THEN** the server SHALL truncate the cached KV state to `reuse_len` only if all sliding-window layers still retain `[reuse_len.saturating_sub(W - 1) .. reuse_len)` without ring-buffer overwrite (`cached_len <= W || cached_len - reuse_len <= 1`); otherwise it SHALL reset the session and prefill from position 0.

#### Scenario: Health and usage reporting
- **WHEN** a client queries `GET /health` or invokes `/v1/chat/completions` / `/v1/completions`
- **THEN** `GET /health` SHALL include `"prefix_cache": true`, and non-streaming usage payloads SHALL include `"prompt_tokens_details":{"cached_tokens":N}`.
