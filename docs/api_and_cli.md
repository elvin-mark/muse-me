# CLI, REPL, and OpenAI HTTP API

## CLI Subcommands

### `run` — One-line Inference

```bash
muse-me run --model <DIR> --prompt <TEXT> [OPTIONS]
```

Options:
- `--model, -m <DIR|FILE>`: Model directory (safetensors/muse/gguf) or standalone `.gguf` file
- `--mmproj <FILE>`: Optional `mmproj` GGUF file for multimodal vision support
- `--draft-model <PATH>`: Optional DFlash / DFlash-2 drafter (HF directory, `.muse` directory, or `.gguf` file)
- `--draft-tokens <N>`: Optional number of draft tokens per speculative block (default: `block_size - 1`)
- `--prompt, -p <TEXT>`: Input prompt
- `--system, -s, --sys, --system-prompt <TEXT>`: Optional system instructions inserted into Muse-Glimmer-1.5's native `<|start|>system<|message|>...<|eot|>` block
- `--system-file, --sysf, --system-prompt-file <PATH>`: Read the system instructions from a text file
- `--reasoning-effort <low|medium|high|xhigh>`: Muse-Glimmer-1.5 reasoning strength (`8`, `32`, `256`, `512`; default `xhigh`)
- `--hide-reasoning`: Suppress `to=self` reasoning blocks in terminal output (still runs native channel parsing)
- `--image, -i <PATH>`: Optional PPM (`P6`/`P3`) or 24/32-bit BMP image
- `--device <cpu|cuda:N>`: Target device (default `cpu`)
- `--threads <N>`: CPU thread count (`0` = auto)
- `--max-tokens <N>`: Maximum generated tokens (default `128`)
- `--temperature <F>`: Sampling temperature (`0.0` = greedy)
- `--top-p <F>`: Nucleus sampling threshold (default `0.9`)
- `--top-k <N>`: Top-k sampling limit (default `40`)
- `--repeat-penalty <F>`: Repetition penalty (default `1.0`)
- `--seed <N>`: RNG seed (default `42`)
- `--raw`: Skip Muse-Glimmer chat template wrapping

### `repl` — Interactive Multi-Turn Chat

```bash
muse-me repl --model <DIR> [--draft-model <PATH>] [--temperature 0.7] [--max-tokens 256]
```

Reuses the KV cache across turns (also accepts `--system` / `--system-file` on startup). Supported commands:
- `/system [TEXT]`: Show the active system prompt, update it (`<TEXT>`), or clear it (`/system clear`), resetting the KV cache
- `/reasoning`: Toggle displaying `to=self` reasoning blocks
- `/image <PATH>`: Attach an image to the next user turn
- `/reset`: Clear the KV cache and start a fresh conversation
- `/help`: Show available commands
- `/quit` / `/exit`: Exit the REPL

### `quantize` — Offline Q8_0 / Q4_0 Quantization

```bash
muse-me quantize \
  --input /path/to/Muse-Glimmer-1.5-30B \
  --output /path/to/Muse-Glimmer-1.5-30B-Q4 \
  --dtype q4_0   # or q8_0
```

Writes a 64-byte-aligned `model.muse` checkpoint (block-quantizing eligible 2D projection/embedding matrices while keeping 1D norms/biases and `position_embedding_table` in `F32`) and copies `config.json` and `tokenizer.json`. The output directory can be passed directly to `--model` in `run`, `repl`, `serve`, and `verify`.

### `serve` — OpenAI-Compatible HTTP/1.1 + SSE Server

```bash
muse-me serve --model <DIR> [--draft-model <PATH>] [--system <TEXT>|--system-file <PATH>] --host 127.0.0.1 --port 8080 --model-name Muse-Glimmer-1.5-30B
```

When `--system` or `--system-file` is configured, `/v1/chat/completions` prepends it as the default system message only when the request does not already include a `"role": "system"` message.

#### Endpoints

- **`GET /health`** — Returns server status, active backend, vision availability, drafter availability, and `"prefix_cache": true`.
- **`GET /v1/models`** — Returns OpenAI model list JSON.
- **`POST /v1/completions`** — Legacy text completions (`prompt`, `max_tokens`, `temperature`, `top_p`, `stream`), with KV prefix caching (`usage.prompt_tokens_details.cached_tokens`).
- **`POST /v1/chat/completions`** — Chat completions (`messages`, `tools`, `tool_choice`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `reasoning_effort`, `stream`), with automatic KV prefix caching across multi-turn conversations and shared system prompts (`usage.prompt_tokens_details.cached_tokens`).
  - **Muse-Glimmer Channel & ATEM Tool Parsing**: Automatically parses `to=self` into `reasoning_content`, `to=commentary`/`to=user` into `content`, and `to=<tool_name>` ATEM XML blocks (`<atem:function_calls>`) into OpenAI `tool_calls` (with `finish_reason: "tool_calls"`), in both streaming SSE and non-streaming modes. Also accepts multi-turn assistant `tool_calls` and `role: "tool"` messages.
  - Supports both plain string `content` and multimodal content arrays:
    ```json
    {
      "model": "Muse-Glimmer-1.5-30B",
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "image_url", "image_url": {"url": "data:image/bmp;base64,..."}},
            {"type": "text", "text": "What is in this image?"}
          ]
        }
      ],
      "max_tokens": 128,
      "stream": true
    }
    ```
  - When `stream: true`, emits standard `text/event-stream` SSE chunks (`chat.completion.chunk`) terminated by `data: [DONE]`.
