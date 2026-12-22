#!/usr/bin/env python3
"""
Cross-verification suite comparing `muse-me` (Rust) against official HuggingFace
`transformers.MuseGlimmerForConditionalGeneration` using a small synthetic model
saved in standard HuggingFace format (`config.json` + `model.safetensors`).

Tests both F32 and BF16 weights across:
  1. Text prefill (len > sliding_window) + multi-step autoregressive decode
  2. Vision encoder + pixel shuffle + adapter + projection (non-square, multi-window)
  3. End-to-end multimodal Image + Text prefill + multi-step decode
  4. End-to-end multimodal Video (grid_t=2) + Text prefill
  5. End-to-end Raw RGB Image & Video preprocessing + vision encoding
  6. CLI (`muse-me run`) and OpenAI HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`)
"""

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "muse-me"


def build_synthetic_model(dtype: torch.dtype = torch.float32):
    torch.manual_seed(42)

    text_cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # Decoupled head_dim (4*32=128 != hidden_size=64), matching 30B
        hidden_activation="silu",
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=4,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
    )

    vision_cfg = MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        patch_size=4,
        patch_temporal=2,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        max_position_embeddings=16,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
        layer_types=["window_attention", "window_attention", "window_attention", "full_attention"],
    )

    cfg = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=100,
        video_token_id=101,
        out_hidden_size=vision_cfg.hidden_size * (vision_cfg.merge_size ** 2),
        projector_hidden_size=48,
        projector_hidden_act="gelu",
    )

    model = MuseGlimmerForConditionalGeneration(cfg)
    model.eval()

    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name and p.ndim == 1:
                p.uniform_(-0.2, 0.2)
            elif "bias" in name:
                p.uniform_(-0.1, 0.1)
            else:
                p.normal_(0.0, 0.08)

    if dtype != torch.float32:
        model = model.to(dtype=dtype)

    return cfg, model


def write_minimal_tokenizer(model_dir: Path, vocab_size: int, image_token_id: int, video_token_id: int):
    vocab = {}
    for i in range(vocab_size):
        if i == 0:
            vocab["<|pad|>"] = i
        elif i == 1:
            vocab["<|begin_of_text|>"] = i
        elif i == 2:
            vocab["<|end_of_text|>"] = i
        elif i == 3:
            vocab["<|header_start|>"] = i
        elif i == 4:
            vocab["<|header_end|>"] = i
        elif i == 5:
            vocab["<|eot|>"] = i
        elif i == 6:
            vocab["<|image_start|>"] = i
        elif i == 7:
            vocab["<|image_end|>"] = i
        elif i == image_token_id:
            vocab["<|patch|>"] = i
        elif i == video_token_id:
            vocab["<|video|>"] = i
        elif 8 <= i < 100:
            ch = chr(32 + (i - 8))
            vocab[ch] = i
        else:
            vocab[f"tok{i}"] = i

    added = [
        {"id": 0, "content": "<|pad|>"},
        {"id": 1, "content": "<|begin_of_text|>"},
        {"id": 2, "content": "<|end_of_text|>"},
        {"id": 3, "content": "<|header_start|>"},
        {"id": 4, "content": "<|header_end|>"},
        {"id": 5, "content": "<|eot|>"},
        {"id": 6, "content": "<|image_start|>"},
        {"id": 7, "content": "<|image_end|>"},
        {"id": image_token_id, "content": "<|patch|>"},
        {"id": video_token_id, "content": "<|video|>"},
    ]
    tok_json = {"added_tokens": added, "model": {"vocab": vocab, "merges": []}}
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json))


def check_close(name: str, a: np.ndarray, b: np.ndarray, atol: float, min_cos: float = 0.0):
    assert a.shape == b.shape, f"{name} shape mismatch: {a.shape} vs {b.shape}"
    diff = np.abs(a - b)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos_sim = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  [{name}] max_abs_err={max_abs:.2e}, mean_abs_err={mean_abs:.2e}, cos_sim={cos_sim:.7f}")
    assert max_abs < atol, f"{name} FAILED: max_abs_err={max_abs} >= {atol}"
    assert cos_sim >= min_cos, f"{name} FAILED: cos_sim={cos_sim} < {min_cos}"


DEVICE = "cpu"


def run_verify_on(device: str, args: list[str]):
    res = subprocess.run([str(BIN), "verify", "--device", device, *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"muse-me verify ({device}) failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def run_verify(args: list[str]):
    run_verify_on(DEVICE, args)


def load_dequantized_muse_into_hf(muse_path: Path, hf_model: MuseGlimmerForConditionalGeneration):
    """Read `model.muse`, dequantize Q8_0/Q4_0 tensors in Python, and load into `hf_model`."""
    raw = muse_path.read_bytes()
    assert raw[:8] == b"MUSEBIN1"
    hdr_len = int.from_bytes(raw[8:16], "little")
    header = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    data_base = (16 + hdr_len + 63) & ~63

    sd = {}
    for name, info in header.items():
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        payload = raw[data_base + start : data_base + end]
        if dtype == "F32":
            arr = np.frombuffer(payload, dtype=np.float32).reshape(shape).copy()
        elif dtype == "Q8_0":
            rows, cols = shape
            n_blocks = rows * (cols // 32)
            blk = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, 36)
            scales = blk[:, :4].copy().view(np.float32)
            qs = blk[:, 4:].view(np.int8).astype(np.float32)
            arr = (qs * scales).reshape(shape)
        elif dtype == "Q4_0":
            rows, cols = shape
            n_blocks = rows * (cols // 32)
            blk = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, 20)
            scales = blk[:, :4].copy().view(np.float32)
            packed = blk[:, 4:]
            lo = (packed & 0x0F).astype(np.int32) - 8
            hi = (packed >> 4).astype(np.int32) - 8
            qs = np.empty((n_blocks, 32), dtype=np.float32)
            qs[:, 0::2] = lo
            qs[:, 1::2] = hi
            arr = (qs * scales).reshape(shape)
        else:
            raise ValueError(f"unexpected dtype {dtype} in .muse")
        sd[name] = torch.from_numpy(arr)

    hf_model.load_state_dict(sd, strict=True)


def run_quantized_parity_suite(quant_dtype: str, fp32_min_cos: float):
    print(f"\n================ CROSS-VERIFICATION ({quant_dtype.upper()}) ================")
    cfg, hf_fp32 = build_synthetic_model(dtype=torch.float32)
    _, hf_deq = build_synthetic_model(dtype=torch.float32)
    tcfg = cfg.text_config
    vcfg = cfg.vision_config
    patch_dim = vcfg.patch_temporal * 3 * vcfg.patch_size * vcfg.patch_size

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        hf_dir = tmpdir / "hf_model"
        quant_dir = tmpdir / f"muse_{quant_dtype}"
        hf_fp32.save_pretrained(hf_dir, safe_serialization=True)
        write_minimal_tokenizer(hf_dir, tcfg.vocab_size, cfg.image_token_id, cfg.video_token_id)

        q_res = subprocess.run(
            [str(BIN), "quantize", "--input", str(hf_dir), "--output", str(quant_dir), "--dtype", quant_dtype],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"  [quantize] {q_res.stderr.strip()}")
        muse_path = quant_dir / "model.muse"
        assert muse_path.is_file()

        # Load the exact dequantized Q8_0/Q4_0 weights into `hf_deq` for bit-exact kernel parity
        load_dequantized_muse_into_hf(muse_path, hf_deq)

        # Suite 1: Text prefill + 4 decode steps (exact parity vs dequantized HF + quality vs FP32 HF)
        print("\n--- Suite 1: Text Prefill + 4 Decode Steps ---")
        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        with torch.no_grad():
            fp32_l0 = hf_fp32(input_ids=torch.tensor([prompt_ids], dtype=torch.long)).logits[0, -1].numpy()

        hf_logits_steps = []
        with torch.no_grad():
            hf_out = hf_deq(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=True)
            l0 = hf_out.logits[0, -1].float().numpy()
            hf_logits_steps.append(l0)
            past_kv = hf_out.past_key_values
            tok = int(np.argmax(l0))
            for _ in range(4):
                step_out = hf_deq(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                lt = step_out.logits[0, -1].float().numpy()
                hf_logits_steps.append(lt)
                past_kv = step_out.past_key_values
                tok = int(np.argmax(lt))

        out_bin = tmpdir / "text_logits.bin"
        run_verify([
            "--model", str(quant_dir),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "4",
            "--output", str(out_bin),
        ])
        rust_logits = np.fromfile(out_bin, dtype=np.float32).reshape(5, tcfg.vocab_size)
        check_close(f"text prefill vs FP32 ({quant_dtype} quality)", fp32_l0, rust_logits[0], atol=0.1, min_cos=fp32_min_cos)
        for s in range(5):
            label = "text prefill (vs dequant HF)" if s == 0 else f"text decode step {s - 1}"
            check_close(label, hf_logits_steps[s], rust_logits[s], atol=2e-2, min_cos=0.998)
            assert int(np.argmax(hf_logits_steps[s])) == int(np.argmax(rust_logits[s])), (
                f"{label} argmax mismatch!"
            )

        # Suite 2: Vision Tower (1x6x8)
        print("\n--- Suite 2: Vision Tower + Pixel Shuffle + Adapter + Projection (1x6x8) ---")
        torch.manual_seed(123)
        img_grid = torch.tensor([[1, 6, 8]], dtype=torch.long)
        img_pixels = torch.randn(48, patch_dim, dtype=torch.float32)
        with torch.no_grad():
            hf_img_feats = hf_deq.get_image_features(
                pixel_values=img_pixels,
                image_grid_thw=img_grid,
            ).pooler_output[0].float().numpy()

        in_pix = tmpdir / "img_pixels.bin"
        out_vis = tmpdir / "img_feats.bin"
        img_pixels.numpy().astype(np.float32).tofile(in_pix)
        run_verify([
            "--model", str(quant_dir),
            "--mode", "vision",
            "--input", str(in_pix),
            "--grid", "1,6,8",
            "--output", str(out_vis),
        ])
        rust_img_feats = np.fromfile(out_vis, dtype=np.float32).reshape(12, tcfg.hidden_size)
        check_close("vision features (image 1x6x8)", hf_img_feats, rust_img_feats, atol=5e-2, min_cos=0.998)

        # Suite 3: Multimodal Image + Text Prefill
        print("\n--- Suite 3: Multimodal Image + Text Prefill ---")
        mm_ids = [1, 10, 20] + [cfg.image_token_id] * 12 + [30, 40]
        with torch.no_grad():
            hf_mm = hf_deq(
                input_ids=torch.tensor([mm_ids], dtype=torch.long),
                pixel_values=img_pixels,
                image_grid_thw=img_grid,
                use_cache=True,
            )
            hf_mm_logits = hf_mm.logits[0, -1].float().numpy()
            pre_emb = hf_deq.model.language_model.embed_tokens(torch.tensor([[1, 10, 20]])).squeeze(0).float().numpy()
            suf_emb = hf_deq.model.language_model.embed_tokens(torch.tensor([[30, 40]])).squeeze(0).float().numpy()

        combined = np.ascontiguousarray(np.concatenate([pre_emb, rust_img_feats, suf_emb], axis=0), dtype=np.float32)
        in_mm = tmpdir / "mm_embeds.bin"
        out_mm = tmpdir / "mm_logits.bin"
        combined.tofile(in_mm)
        run_verify([
            "--model", str(quant_dir),
            "--mode", "prefill-embed",
            "--input", str(in_mm),
            "--decode-steps", "0",
            "--output", str(out_mm),
        ])
        rust_mm_logits = np.fromfile(out_mm, dtype=np.float32)
        check_close("image+text prefill", hf_mm_logits, rust_mm_logits, atol=2e-2, min_cos=0.998)
        assert int(np.argmax(hf_mm_logits)) == int(np.argmax(rust_mm_logits))

        # Suite 4: CLI `run` smoke test on quantized model
        cli_res = subprocess.run(
            [str(BIN), "run", "--model", str(quant_dir), "--prompt", "hello", "--max-tokens", "4"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"  [cli run ({quant_dtype})] succeeded (stdout={cli_res.stdout.strip()!r})")


def hf_name_to_gguf(name: str) -> str:
    """Map HF MuseGlimmer state_dict key to standard llama.cpp GGUF tensor name."""
    direct = {
        "model.language_model.embed_tokens.weight": "token_embd.weight",
        "model.language_model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
        "model.vision_tower.patch_embedder.patch_embedding.weight": "v.patch_embd.weight",
        "model.vision_tower.patch_embedder.position_embedding_table.weight": "v.position_embd.weight",
        "model.vision_tower.ln_pre.weight": "v.pre_ln.weight",
        "model.vision_tower.ln_pre.bias": "v.pre_ln.bias",
        "model.vision_tower.ln_post.weight": "v.post_ln.weight",
        "model.vision_tower.ln_post.bias": "v.post_ln.bias",
        "model.vision_adapter.fc1.weight": "mm.0.weight",
        "model.vision_adapter.fc2.weight": "mm.2.weight",
        "model.vision_projection.weight": "mm.proj.weight",
    }
    if name in direct:
        return direct[name]
    if name.startswith("model.language_model.layers."):
        parts = name.split(".")
        l, rest = parts[3], ".".join(parts[4:])
        lm_map = {
            "input_layernorm.weight": "attn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.gate_proj.weight": "attn_gate.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "post_attention_layernorm.weight": "post_attention_norm.weight",
            "pre_feedforward_layernorm.weight": "ffn_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
        }
        return f"blk.{l}.{lm_map[rest]}"
    if name.startswith("model.vision_tower.layers."):
        parts = name.split(".")
        l, rest = parts[3], ".".join(parts[4:])
        v_map = {
            "norm1.weight": "ln1.weight",
            "norm1.bias": "ln1.bias",
            "attn.q_proj.weight": "attn_q.weight",
            "attn.q_proj.bias": "attn_q.bias",
            "attn.k_proj.weight": "attn_k.weight",
            "attn.k_proj.bias": "attn_k.bias",
            "attn.v_proj.weight": "attn_v.weight",
            "attn.v_proj.bias": "attn_v.bias",
            "attn.proj.weight": "attn_out.weight",
            "attn.proj.bias": "attn_out.bias",
            "norm2.weight": "ln2.weight",
            "norm2.bias": "ln2.bias",
            "mlp.fc1.weight": "ffn_up.weight",
            "mlp.fc1.bias": "ffn_up.bias",
            "mlp.fc2.weight": "ffn_down.weight",
            "mlp.fc2.bias": "ffn_down.bias",
        }
        return f"v.blk.{l}.{v_map[rest]}"
    return name


def quantize_ggml_q8_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    rows, cols = arr.shape
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.where(scales_f32 > 0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.round(blocks * inv), -127, 127).astype(np.int8)
    # Vectorized pack: [n_blocks, 34]
    packed = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    packed[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = qs.view(np.uint8)
    deq = (qs.astype(np.float32) * scales_f32).reshape(rows, cols)
    return packed.tobytes(), deq


def quantize_ggml_q4_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    rows, cols = arr.shape
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales_f16 = (amax / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.where(scales_f32 > 0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.round(blocks * inv) + 8, 0, 15).astype(np.uint8)
    # GGML Q4_0 split-half nibble layout: low = qs[:, :16], high = qs[:, 16:]
    packed_nib = (qs[:, :16] & 0x0F) | ((qs[:, 16:] & 0x0F) << 4)
    packed = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    packed[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = packed_nib
    deq = ((qs.astype(np.int32) - 8).astype(np.float32) * scales_f32).reshape(rows, cols)
    return packed.tobytes(), deq


def export_standalone_gguf(
    cfg: MuseGlimmerConfig,
    hf_model: MuseGlimmerForConditionalGeneration,
    out_path: Path,
    quant_mode: str,
) -> dict[str, torch.Tensor]:
    """Write a standalone GGUF v3 file with llama.cpp names + embedded metadata & tokenizer."""
    tcfg = cfg.text_config
    vcfg = cfg.vision_config
    alignment = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_kv_str(k: str, v: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    def pack_kv_u32(k: str, v: int) -> bytes:
        return pack_str(k) + struct.pack("<II", 4, v)

    def pack_kv_f32(k: str, v: float) -> bytes:
        return pack_str(k) + struct.pack("<If", 6, v)

    def pack_kv_str_arr(k: str, vals: list[str]) -> bytes:
        buf = pack_str(k) + struct.pack("<IIQ", 9, 8, len(vals))
        for s in vals:
            buf += pack_str(s)
        return buf

    def pack_kv_f32_arr(k: str, vals: list[float]) -> bytes:
        return pack_str(k) + struct.pack("<IIQ", 9, 6, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)

    vocab_list = []
    for i in range(tcfg.vocab_size):
        if i == 0:
            vocab_list.append("<|pad|>")
        elif i == 1:
            vocab_list.append("<|begin_of_text|>")
        elif i == 2:
            vocab_list.append("<|end_of_text|>")
        elif i == 3:
            vocab_list.append("<|header_start|>")
        elif i == 4:
            vocab_list.append("<|header_end|>")
        elif i == 5:
            vocab_list.append("<|eot|>")
        elif i == 6:
            vocab_list.append("<|image_start|>")
        elif i == 7:
            vocab_list.append("<|image_end|>")
        elif i == cfg.image_token_id:
            vocab_list.append("<|patch|>")
        elif i == cfg.video_token_id:
            vocab_list.append("<|video|>")
        elif 8 <= i < 100:
            vocab_list.append(chr(32 + (i - 8)))
        else:
            vocab_list.append(f"tok{i}")

    kvs = [
        pack_kv_str("general.architecture", "muse_glimmer"),
        pack_kv_u32("general.alignment", alignment),
        pack_kv_u32("muse_glimmer.vocab_size", tcfg.vocab_size),
        pack_kv_u32("muse_glimmer.embedding_length", tcfg.hidden_size),
        pack_kv_u32("muse_glimmer.feed_forward_length", tcfg.intermediate_size),
        pack_kv_u32("muse_glimmer.block_count", tcfg.num_hidden_layers),
        pack_kv_u32("muse_glimmer.attention.head_count", tcfg.num_attention_heads),
        pack_kv_u32("muse_glimmer.attention.head_count_kv", tcfg.num_key_value_heads),
        pack_kv_u32("muse_glimmer.attention.key_length", tcfg.head_dim),
        pack_kv_u32("muse_glimmer.context_length", tcfg.max_position_embeddings),
        pack_kv_f32("muse_glimmer.attention.layer_norm_rms_epsilon", tcfg.rms_norm_eps),
        pack_kv_f32("muse.post_norm_eps", tcfg.post_norm_eps),
        pack_kv_u32("muse_glimmer.attention.sliding_window", tcfg.sliding_window),
        pack_kv_f32("muse.qk_scale_factor", tcfg.qk_scale_factor),
        pack_kv_f32("muse.output_multiplier", tcfg.output_multiplier),
        pack_kv_f32("muse_glimmer.final_logit_softcapping", tcfg.final_logit_softcapping),
        pack_kv_f32("muse_glimmer.rope.freq_base", tcfg.rope_parameters["rope_theta"]),
        pack_kv_str_arr("muse.layer_types", list(tcfg.layer_types)),
        pack_kv_f32_arr("muse.layer_rope_theta", [float(x) for x in tcfg.layer_rope_theta]),
        pack_kv_u32("tokenizer.ggml.bos_token_id", tcfg.bos_token_id),
        pack_kv_u32("tokenizer.ggml.eos_token_id", tcfg.eos_token_id),
        pack_kv_u32("tokenizer.ggml.padding_token_id", tcfg.pad_token_id),
        pack_kv_str_arr("tokenizer.ggml.tokens", vocab_list),
        pack_kv_u32("clip.vision.embedding_length", vcfg.hidden_size),
        pack_kv_u32("clip.vision.feed_forward_length", vcfg.intermediate_size),
        pack_kv_u32("clip.vision.block_count", vcfg.num_hidden_layers),
        pack_kv_u32("clip.vision.attention.head_count", vcfg.num_attention_heads),
        pack_kv_u32("clip.vision.patch_size", vcfg.patch_size),
        pack_kv_u32("muse.vision.patch_temporal", vcfg.patch_temporal),
        pack_kv_u32("muse.vision.merge_size", vcfg.merge_size),
        pack_kv_u32("muse.vision.pos_emb_height", vcfg.pos_emb_height),
        pack_kv_u32("muse.vision.pos_emb_width", vcfg.pos_emb_width),
        pack_kv_f32("clip.vision.attention.layer_norm_epsilon", vcfg.layer_norm_eps),
        pack_kv_f32("muse.vision.rope_theta", vcfg.rope_parameters["rope_theta"]),
        pack_kv_str_arr("muse.vision.layer_types", list(vcfg.layer_types)),
        pack_kv_u32("muse.image_token_id", cfg.image_token_id),
        pack_kv_u32("muse.video_token_id", cfg.video_token_id),
        pack_kv_u32("muse.projector_hidden_size", cfg.projector_hidden_size),
    ]

    tensor_entries = []
    payloads = []
    deq_sd = {}
    cur_off = 0

    for hf_name, param in hf_model.state_dict().items():
        arr = np.ascontiguousarray(param.detach().cpu().float().numpy())
        gguf_name = hf_name_to_gguf(hf_name)
        use_quant = (
            arr.ndim == 2
            and arr.shape[1] % 32 == 0
            and arr.size >= 1024
            and "position_embedding_table" not in hf_name
        )
        if use_quant and quant_mode == "q8_0":
            raw_b, deq_arr = quantize_ggml_q8_0(arr)
            ggml_type = 8
        elif use_quant and quant_mode == "q4_0":
            raw_b, deq_arr = quantize_ggml_q4_0(arr)
            ggml_type = 2
        else:
            raw_b = arr.tobytes()
            deq_arr = arr
            ggml_type = 0

        deq_sd[hf_name] = torch.from_numpy(deq_arr)
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            payloads.append(b"\x00" * pad)
            cur_off += pad
        # GGUF stores dims reversed: [ne0, ne1, ...]
        ggml_dims = list(reversed(arr.shape))
        tensor_entries.append((gguf_name, ggml_dims, ggml_type, cur_off))
        payloads.append(raw_b)
        cur_off += len(raw_b)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensor_entries), len(kvs))
    for kv in kvs:
        buf += kv
    for gname, gdims, gtype, goff in tensor_entries:
        buf += pack_str(gname)
        buf += struct.pack("<I", len(gdims))
        for d in gdims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, goff)

    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    if hdr_pad:
        buf += b"\x00" * hdr_pad
    for p in payloads:
        buf += p

    out_path.write_bytes(buf)
    return deq_sd


def run_gguf_parity_suite(quant_mode: str):
    print(f"\n================ CROSS-VERIFICATION (STANDALONE GGUF v3 {quant_mode.upper()}) ================")
    cfg, hf_fp32 = build_synthetic_model(dtype=torch.float32)
    _, hf_deq = build_synthetic_model(dtype=torch.float32)
    tcfg = cfg.text_config
    vcfg = cfg.vision_config
    patch_dim = vcfg.patch_temporal * 3 * vcfg.patch_size * vcfg.patch_size

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        gguf_path = tmpdir / f"muse_{quant_mode}.gguf"
        deq_sd = export_standalone_gguf(cfg, hf_fp32, gguf_path, quant_mode)
        hf_deq.load_state_dict(deq_sd, strict=True)
        print(f"  [gguf] wrote standalone {gguf_path.name} ({gguf_path.stat().st_size / 1024:.1f} KB, no config.json/tokenizer.json)")

        # Text prefill + 4 decode steps
        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        hf_logits_steps = []
        with torch.no_grad():
            hf_out = hf_deq(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=True)
            l0 = hf_out.logits[0, -1].float().numpy()
            hf_logits_steps.append(l0)
            past_kv = hf_out.past_key_values
            tok = int(np.argmax(l0))
            for _ in range(4):
                step_out = hf_deq(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                lt = step_out.logits[0, -1].float().numpy()
                hf_logits_steps.append(lt)
                past_kv = step_out.past_key_values
                tok = int(np.argmax(lt))

        out_bin = tmpdir / "gguf_text_logits.bin"
        run_verify([
            "--model", str(gguf_path),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "4",
            "--output", str(out_bin),
        ])
        rust_logits = np.fromfile(out_bin, dtype=np.float32).reshape(5, tcfg.vocab_size)
        for s in range(5):
            label = "gguf text prefill" if s == 0 else f"gguf text decode step {s - 1}"
            check_close(label, hf_logits_steps[s], rust_logits[s], atol=2e-2, min_cos=0.998)
            assert int(np.argmax(hf_logits_steps[s])) == int(np.argmax(rust_logits[s]))

        # Vision 1x6x8
        torch.manual_seed(123)
        img_grid = torch.tensor([[1, 6, 8]], dtype=torch.long)
        img_pixels = torch.randn(48, patch_dim, dtype=torch.float32)
        with torch.no_grad():
            hf_img_feats = hf_deq.get_image_features(
                pixel_values=img_pixels,
                image_grid_thw=img_grid,
            ).pooler_output[0].float().numpy()

        in_pix = tmpdir / "img_pixels.bin"
        out_vis = tmpdir / "gguf_img_feats.bin"
        img_pixels.numpy().astype(np.float32).tofile(in_pix)
        run_verify([
            "--model", str(gguf_path),
            "--mode", "vision",
            "--input", str(in_pix),
            "--grid", "1,6,8",
            "--output", str(out_vis),
        ])
        rust_img_feats = np.fromfile(out_vis, dtype=np.float32).reshape(12, tcfg.hidden_size)
        check_close("gguf vision features (1x6x8)", hf_img_feats, rust_img_feats, atol=5e-2, min_cos=0.998)

        # CLI `run` directly on standalone .gguf using embedded tokenizer
        cli_res = subprocess.run(
            [str(BIN), "run", "--model", str(gguf_path), "--prompt", "hello", "--max-tokens", "4"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"  [cli run (standalone {quant_mode}.gguf)] succeeded (stdout={cli_res.stdout.strip()!r})")


def run_parity_suite(dtype: torch.dtype, atol: float):
    dtype_label = "F32" if dtype == torch.float32 else "BF16"
    print(f"\n================ CROSS-VERIFICATION ({dtype_label}, atol={atol}) ================")
    cfg, hf_model = build_synthetic_model(dtype=dtype)
    tcfg = cfg.text_config
    vcfg = cfg.vision_config
    patch_dim = vcfg.patch_temporal * 3 * vcfg.patch_size * vcfg.patch_size

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        model_dir = tmpdir / "hf_model"
        hf_model.save_pretrained(model_dir, safe_serialization=True)
        write_minimal_tokenizer(model_dir, tcfg.vocab_size, cfg.image_token_id, cfg.video_token_id)

        # ------------------------------------------------------------------
        # SUITE 1: Text Prefill (len=7 > sliding_window=4) + 4 Decode Steps
        # ------------------------------------------------------------------
        print("\n--- Suite 1: Text Prefill + 4 Decode Steps ---")
        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        hf_logits_steps = []
        with torch.no_grad():
            hf_out = hf_model(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=True)
            l0 = hf_out.logits[0, -1].float().numpy()
            hf_logits_steps.append(l0)
            past_kv = hf_out.past_key_values
            tok = int(np.argmax(l0))
            for _ in range(4):
                step_out = hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                lt = step_out.logits[0, -1].float().numpy()
                hf_logits_steps.append(lt)
                past_kv = step_out.past_key_values
                tok = int(np.argmax(lt))

        out_bin = tmpdir / "text_logits.bin"
        run_verify([
            "--model", str(model_dir),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "4",
            "--output", str(out_bin),
        ])
        rust_logits = np.fromfile(out_bin, dtype=np.float32).reshape(5, tcfg.vocab_size)
        for s in range(5):
            label = "text prefill" if s == 0 else f"text decode step {s - 1}"
            check_close(label, hf_logits_steps[s], rust_logits[s], atol=atol)
            assert int(np.argmax(hf_logits_steps[s])) == int(np.argmax(rust_logits[s])), (
                f"{label} argmax mismatch!"
            )

        # ------------------------------------------------------------------
        # SUITE 2: Vision Encoder + Adapter + Projection (non-square multi-window)
        # ------------------------------------------------------------------
        print("\n--- Suite 2: Vision Tower + Pixel Shuffle + Adapter + Projection (1x6x8) ---")
        torch.manual_seed(123)
        img_grid = torch.tensor([[1, 6, 8]], dtype=torch.long)
        img_pixels = torch.randn(48, patch_dim, dtype=torch.float32)
        with torch.no_grad():
            hf_img_feats = hf_model.get_image_features(
                pixel_values=img_pixels.to(dtype=dtype),
                image_grid_thw=img_grid,
            ).pooler_output[0].float().numpy()

        in_pix = tmpdir / "img_pixels.bin"
        out_vis = tmpdir / "img_feats.bin"
        img_pixels.numpy().astype(np.float32).tofile(in_pix)
        run_verify([
            "--model", str(model_dir),
            "--mode", "vision",
            "--input", str(in_pix),
            "--grid", "1,6,8",
            "--output", str(out_vis),
        ])
        rust_img_feats = np.fromfile(out_vis, dtype=np.float32).reshape(12, tcfg.hidden_size)
        check_close("vision features (image 1x6x8)", hf_img_feats, rust_img_feats, atol=atol)

        # ------------------------------------------------------------------
        # SUITE 3: Multimodal Image + Text Prefill + 3 Decode Steps
        # ------------------------------------------------------------------
        print("\n--- Suite 3: Multimodal Image + Text Prefill + 3 Decode Steps ---")
        mm_ids = [1, 10, 20] + [cfg.image_token_id] * 12 + [30, 40]
        hf_mm_steps = []
        with torch.no_grad():
            hf_mm = hf_model(
                input_ids=torch.tensor([mm_ids], dtype=torch.long),
                pixel_values=img_pixels.to(dtype=dtype),
                image_grid_thw=img_grid,
                use_cache=True,
            )
            ml0 = hf_mm.logits[0, -1].float().numpy()
            hf_mm_steps.append(ml0)
            mm_kv = hf_mm.past_key_values
            tok = int(np.argmax(ml0))
            for _ in range(3):
                step_out = hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=mm_kv,
                    use_cache=True,
                )
                mlt = step_out.logits[0, -1].float().numpy()
                hf_mm_steps.append(mlt)
                mm_kv = step_out.past_key_values
                tok = int(np.argmax(mlt))

            pre_emb = hf_model.model.language_model.embed_tokens(torch.tensor([[1, 10, 20]])).squeeze(0).float().numpy()
            suf_emb = hf_model.model.language_model.embed_tokens(torch.tensor([[30, 40]])).squeeze(0).float().numpy()

        combined = np.ascontiguousarray(np.concatenate([pre_emb, rust_img_feats, suf_emb], axis=0), dtype=np.float32)
        in_mm = tmpdir / "mm_embeds.bin"
        out_mm = tmpdir / "mm_logits.bin"
        combined.tofile(in_mm)
        run_verify([
            "--model", str(model_dir),
            "--mode", "prefill-embed",
            "--input", str(in_mm),
            "--decode-steps", "3",
            "--output", str(out_mm),
        ])
        rust_mm_logits = np.fromfile(out_mm, dtype=np.float32).reshape(4, tcfg.vocab_size)
        for s in range(4):
            label = "image+text prefill" if s == 0 else f"image+text decode step {s - 1}"
            check_close(label, hf_mm_steps[s], rust_mm_logits[s], atol=atol)
            assert int(np.argmax(hf_mm_steps[s])) == int(np.argmax(rust_mm_logits[s]))

        # ------------------------------------------------------------------
        # SUITE 4: Multimodal Video (grid_t=2, 2x4x6) + Text Prefill
        # ------------------------------------------------------------------
        print("\n--- Suite 4: Multimodal Video (2x4x6) + Text Prefill ---")
        torch.manual_seed(456)
        vid_grid = torch.tensor([[2, 4, 6]], dtype=torch.long)
        vid_pixels = torch.randn(48, patch_dim, dtype=torch.float32)
        with torch.no_grad():
            hf_vid_feats = hf_model.get_video_features(
                pixel_values_videos=vid_pixels.to(dtype=dtype),
                video_grid_thw=vid_grid,
            ).pooler_output[0].float().numpy()

        in_vpix = tmpdir / "vid_pixels.bin"
        out_vvis = tmpdir / "vid_feats.bin"
        vid_pixels.numpy().astype(np.float32).tofile(in_vpix)
        run_verify([
            "--model", str(model_dir),
            "--mode", "vision",
            "--input", str(in_vpix),
            "--grid", "2,4,6",
            "--output", str(out_vvis),
        ])
        rust_vid_feats = np.fromfile(out_vvis, dtype=np.float32).reshape(12, tcfg.hidden_size)
        check_close("vision features (video 2x4x6)", hf_vid_feats, rust_vid_feats, atol=atol)

        vid_ids = [1, 12] + [cfg.video_token_id] * 12 + [55]
        with torch.no_grad():
            hf_vm = hf_model(
                input_ids=torch.tensor([vid_ids], dtype=torch.long),
                pixel_values_videos=vid_pixels.to(dtype=dtype),
                video_grid_thw=vid_grid,
                use_cache=True,
            )
            hf_vm_logits = hf_vm.logits[0, -1].float().numpy()
            vpre = hf_model.model.language_model.embed_tokens(torch.tensor([[1, 12]])).squeeze(0).float().numpy()
            vsuf = hf_model.model.language_model.embed_tokens(torch.tensor([[55]])).squeeze(0).float().numpy()

        vcombined = np.ascontiguousarray(np.concatenate([vpre, rust_vid_feats, vsuf], axis=0), dtype=np.float32)
        in_vm = tmpdir / "vm_embeds.bin"
        out_vm = tmpdir / "vm_logits.bin"
        vcombined.tofile(in_vm)
        run_verify([
            "--model", str(model_dir),
            "--mode", "prefill-embed",
            "--input", str(in_vm),
            "--decode-steps", "0",
            "--output", str(out_vm),
        ])
        rust_vm_logits = np.fromfile(out_vm, dtype=np.float32)
        check_close("video+text prefill", hf_vm_logits, rust_vm_logits, atol=atol)
        assert int(np.argmax(hf_vm_logits)) == int(np.argmax(rust_vm_logits))

        # ------------------------------------------------------------------
        # SUITE 5: End-to-End Raw RGB Image & Video Preprocessing
        # ------------------------------------------------------------------
        print("\n--- Suite 5: End-to-End Raw RGB Image & Video Preprocessing ---")
        rng = np.random.default_rng(777)
        rgb_img = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        ps, pt = vcfg.patch_size, vcfg.patch_temporal
        img_t = torch.from_numpy(rgb_img).permute(2, 0, 1).float().unsqueeze(0)
        img_t = (img_t / 255.0 - 0.5) / 0.5
        gh, gw = 24 // ps, 32 // ps
        img_patches = (
            img_t.view(1, 3, gh, ps, gw, ps)
            .permute(0, 2, 4, 1, 3, 5)
            .unsqueeze(3)
            .expand(-1, -1, -1, pt, -1, -1, -1)
            .reshape(gh * gw, pt * 3 * ps * ps)
        )
        with torch.no_grad():
            hf_rgb_feats = hf_model.get_image_features(
                pixel_values=img_patches.to(dtype=dtype),
                image_grid_thw=torch.tensor([[1, gh, gw]], dtype=torch.long),
            ).pooler_output[0].float().numpy()

        in_rgb = tmpdir / "img.rgb"
        out_rgb = tmpdir / "rgb_feats.bin"
        rgb_img.tofile(in_rgb)
        run_verify([
            "--model", str(model_dir),
            "--mode", "rgb-image",
            "--input", str(in_rgb),
            "--dims", "32,24",
            "--output", str(out_rgb),
        ])
        rust_rgb_feats = np.fromfile(out_rgb, dtype=np.float32).reshape(hf_rgb_feats.shape)
        check_close("raw RGB image -> vision features", hf_rgb_feats, rust_rgb_feats, atol=atol)

        rgb_vid = rng.integers(0, 256, size=(3, 16, 24, 3), dtype=np.uint8)
        vid_t = torch.from_numpy(rgb_vid).permute(0, 3, 1, 2).float().unsqueeze(0)
        vid_t = (vid_t / 255.0 - 0.5) / 0.5
        vid_t = torch.cat([vid_t, vid_t[:, -1:]], dim=1)
        vgt, vgh, vgw = 4 // pt, 16 // ps, 24 // ps
        vid_patches = (
            vid_t.view(1, vgt, pt, 3, vgh, ps, vgw, ps)
            .permute(0, 1, 4, 6, 2, 3, 5, 7)
            .reshape(vgt * vgh * vgw, pt * 3 * ps * ps)
        )
        with torch.no_grad():
            hf_rv_feats = hf_model.get_video_features(
                pixel_values_videos=vid_patches.to(dtype=dtype),
                video_grid_thw=torch.tensor([[vgt, vgh, vgw]], dtype=torch.long),
            ).pooler_output[0].float().numpy()

        in_vrgb = tmpdir / "vid.rgb"
        out_vrgb = tmpdir / "vrgb_feats.bin"
        rgb_vid.tofile(in_vrgb)
        run_verify([
            "--model", str(model_dir),
            "--mode", "rgb-video",
            "--input", str(in_vrgb),
            "--dims", "3,24,16",
            "--output", str(out_vrgb),
        ])
        rust_vrgb_feats = np.fromfile(out_vrgb, dtype=np.float32).reshape(hf_rv_feats.shape)
        check_close("raw RGB video (3->4 frames) -> vision features", hf_rv_feats, rust_vrgb_feats, atol=atol)

        # ------------------------------------------------------------------
        # SUITE 6 (F32 only): CLI `run` & OpenAI HTTP Server Smoke Test
        # ------------------------------------------------------------------
        if dtype == torch.float32:
            print("\n--- Suite 6: CLI `run` & OpenAI HTTP Server End-to-End Smoke Test ---")
            cli_res = subprocess.run(
                [str(BIN), "run", "--model", str(model_dir), "--prompt", "hello", "--max-tokens", "4"],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"  [cli run] succeeded (stdout={cli_res.stdout.strip()!r})")

            port = 18942
            srv = subprocess.Popen(
                [str(BIN), "serve", "--model", str(model_dir), "--host", "127.0.0.1", "--port", str(port)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                for _ in range(30):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.1)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    models_resp = json.loads(r.read().decode())
                    assert models_resp["object"] == "list"
                    print(f"  [GET /v1/models] ok ({models_resp['data'][0]['id']})")

                req_body = json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    chat_resp = json.loads(r.read().decode())
                    assert chat_resp["object"] == "chat.completion"
                    assert len(chat_resp["choices"]) == 1
                    print(f"  [POST /v1/chat/completions] ok (tokens={chat_resp['usage']['completion_tokens']})")

                req_stream = json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 3,
                    "stream": True,
                }).encode()
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=req_stream,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req2, timeout=5) as r:
                    sse = r.read().decode()
                    assert "data: [DONE]" in sse
                    print("  [POST /v1/chat/completions stream=true] ok (SSE received [DONE])")
            finally:
                srv.terminate()
                srv.wait(timeout=5)


def permute_neox_to_interleaved(w: np.ndarray, num_heads: int, head_dim: int) -> np.ndarray:
    """Permute Q/K projection rows from HF NeoX [h, 2, half] to llama.cpp interleaved [h, half, 2]."""
    in_dim = w.shape[1]
    return (
        w.reshape(num_heads, 2, head_dim // 2, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(num_heads * head_dim, in_dim)
        .copy()
    )


def export_llamacpp_muse_glimmer_gguf(
    cfg: MuseGlimmerConfig,
    hf_model: MuseGlimmerForConditionalGeneration,
    out_path: Path,
    quant_mode: str = "q8_0",
) -> dict[str, torch.Tensor]:
    """Export a GGUF v3 matching exact llama.cpp `muse-glimmer` conversion conventions:
    - general.architecture = "muse-glimmer"
    - pre-centered (+1.0) layer norms
    - explicit attn_q_norm (= qk_scale_factor) & attn_k_norm (= 1.0)
    - interleaved (2j, 2j+1) Q/K weight row permutation
    - 4D singleton dims (cols, rows, 1, 1)
    - sliding_window_pattern (1 = sliding, 0 = full) and logit_scale
    """
    tcfg = cfg.text_config
    alignment = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_kv_str(k: str, v: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    def pack_kv_u32(k: str, v: int) -> bytes:
        return pack_str(k) + struct.pack("<II", 4, v)

    def pack_kv_f32(k: str, v: float) -> bytes:
        return pack_str(k) + struct.pack("<If", 6, v)

    def pack_kv_u32_arr(k: str, vals: list[int]) -> bytes:
        return pack_str(k) + struct.pack("<IIQ", 9, 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)

    def pack_kv_str_arr(k: str, vals: list[str]) -> bytes:
        buf = pack_str(k) + struct.pack("<IIQ", 9, 8, len(vals))
        for s in vals:
            buf += pack_str(s)
        return buf

    vocab_list = [f"tok{i}" for i in range(tcfg.vocab_size)]
    vocab_list[0], vocab_list[1], vocab_list[2] = "<|pad|>", "<|begin_of_text|>", "<|end_of_text|>"

    swa_pattern = [1 if lt == "sliding_attention" else 0 for lt in tcfg.layer_types]
    kvs = [
        pack_kv_str("general.architecture", "muse-glimmer"),
        pack_kv_u32("general.alignment", alignment),
        pack_kv_u32("muse-glimmer.vocab_size", tcfg.vocab_size),
        pack_kv_u32("muse-glimmer.embedding_length", tcfg.hidden_size),
        pack_kv_u32("muse-glimmer.feed_forward_length", tcfg.intermediate_size),
        pack_kv_u32("muse-glimmer.block_count", tcfg.num_hidden_layers),
        pack_kv_u32("muse-glimmer.attention.head_count", tcfg.num_attention_heads),
        pack_kv_u32("muse-glimmer.attention.head_count_kv", tcfg.num_key_value_heads),
        pack_kv_u32("muse-glimmer.attention.key_length", tcfg.head_dim),
        pack_kv_u32("muse-glimmer.context_length", tcfg.max_position_embeddings),
        pack_kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", tcfg.rms_norm_eps),
        pack_kv_u32("muse-glimmer.attention.sliding_window", tcfg.sliding_window),
        pack_kv_u32_arr("muse-glimmer.attention.sliding_window_pattern", swa_pattern),
        pack_kv_f32("muse-glimmer.logit_scale", tcfg.output_multiplier),
        pack_kv_f32("muse-glimmer.final_logit_softcapping", tcfg.final_logit_softcapping),
        pack_kv_f32("muse-glimmer.rope.freq_base", tcfg.rope_parameters["rope_theta"]),
        pack_kv_u32("tokenizer.ggml.bos_token_id", tcfg.bos_token_id),
        pack_kv_u32("tokenizer.ggml.eos_token_id", tcfg.eos_token_id),
        pack_kv_u32("tokenizer.ggml.padding_token_id", tcfg.pad_token_id),
        pack_kv_str_arr("tokenizer.ggml.tokens", vocab_list),
    ]

    tensor_entries = []
    payloads = []
    deq_sd = {}
    cur_off = 0

    def add_tensor(gname: str, arr: np.ndarray, ggml_type: int, raw_b: bytes):
        nonlocal cur_off
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            payloads.append(b"\x00" * pad)
            cur_off += pad
        # Emit 4D singleton dims like llama.cpp: (ne0, ne1, 1, 1)
        dims = list(reversed(arr.shape))
        while len(dims) < 4:
            dims.append(1)
        tensor_entries.append((gname, dims, ggml_type, cur_off))
        payloads.append(raw_b)
        cur_off += len(raw_b)

    for hf_name, param in hf_model.state_dict().items():
        arr = np.ascontiguousarray(param.detach().cpu().float().numpy())
        if not (hf_name.startswith("model.language_model.") or hf_name == "lm_head.weight"):
            deq_sd[hf_name] = torch.from_numpy(arr)
            continue

        gguf_name = hf_name_to_gguf(hf_name)
        is_centered_norm = any(
            s in hf_name
            for s in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            )
        )
        export_arr = arr + 1.0 if is_centered_norm else arr

        is_q = hf_name.endswith("self_attn.q_proj.weight")
        is_k = hf_name.endswith("self_attn.k_proj.weight")
        if is_q:
            export_arr = permute_neox_to_interleaved(export_arr, tcfg.num_attention_heads, tcfg.head_dim)
        elif is_k:
            export_arr = permute_neox_to_interleaved(export_arr, tcfg.num_key_value_heads, tcfg.head_dim)

        use_quant = export_arr.ndim == 2 and export_arr.shape[1] % 32 == 0 and export_arr.size >= 1024
        if use_quant and quant_mode == "q8_0":
            raw_b, deq_export = quantize_ggml_q8_0(export_arr)
            ggml_type = 8
        elif use_quant and quant_mode == "q4_k" and export_arr.shape[1] % 256 == 0:
            raw_b, deq_export = quantize_ggml_q4_k(export_arr)
            ggml_type = 12
        else:
            raw_b, deq_export = export_arr.tobytes(), export_arr
            ggml_type = 0

        add_tensor(gguf_name, export_arr, ggml_type, raw_b)

        # Invert conversion transforms to reconstruct equivalent HF weight for exact reference
        hf_deq = deq_export
        if is_centered_norm:
            hf_deq = hf_deq - 1.0
        elif is_q:
            # Inverse of permute_neox_to_interleaved: [h, half, 2] -> [h, 2, half]
            hf_deq = (
                hf_deq.reshape(tcfg.num_attention_heads, tcfg.head_dim // 2, 2, hf_deq.shape[1])
                .transpose(0, 2, 1, 3)
                .reshape(hf_deq.shape)
                .copy()
            )
        elif is_k:
            hf_deq = (
                hf_deq.reshape(tcfg.num_key_value_heads, tcfg.head_dim // 2, 2, hf_deq.shape[1])
                .transpose(0, 2, 1, 3)
                .reshape(hf_deq.shape)
                .copy()
            )
        deq_sd[hf_name] = torch.from_numpy(hf_deq)

    # Synthesize explicit attn_q_norm (= qk_scale_factor) and attn_k_norm (= 1.0) per layer
    for l in range(tcfg.num_hidden_layers):
        qn = np.full((tcfg.head_dim,), tcfg.qk_scale_factor, dtype=np.float32)
        kn = np.full((tcfg.head_dim,), 1.0, dtype=np.float32)
        add_tensor(f"blk.{l}.attn_q_norm.weight", qn, 0, qn.tobytes())
        add_tensor(f"blk.{l}.attn_k_norm.weight", kn, 0, kn.tobytes())

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensor_entries), len(kvs))
    for kv in kvs:
        buf += kv
    for gname, gdims, gtype, goff in tensor_entries:
        buf += pack_str(gname)
        buf += struct.pack("<I", len(gdims))
        for d in gdims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, goff)

    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    if hdr_pad:
        buf += b"\x00" * hdr_pad
    for p in payloads:
        buf += p

    out_path.write_bytes(buf)
    return deq_sd


def quantize_ggml_q4_k(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize a 2D array (`cols % 256 == 0`) into GGML Q4_K (144B / 256 elems)."""
    rows, cols = arr.shape
    assert cols % 256 == 0
    sblocks = arr.reshape(-1, 8, 32)
    n_sb = sblocks.shape[0]
    packed = np.zeros((n_sb, 144), dtype=np.uint8)
    deq = np.zeros_like(sblocks, dtype=np.float32)

    for b in range(n_sb):
        sb = sblocks[b]
        mins = np.maximum(0.0, -sb.min(axis=1))
        maxs = np.maximum(0.0, sb.max(axis=1))
        scales_f = (maxs + mins) / 15.0

        d_f16 = np.float16(scales_f.max() / 63.0)
        dmin_f16 = np.float16(mins.max() / 63.0)
        d_f32 = float(d_f16.astype(np.float32))
        dmin_f32 = float(dmin_f16.astype(np.float32))

        sc = np.clip(np.round(scales_f / d_f32) if d_f32 > 0 else 0, 0, 63).astype(np.uint8)
        mn = np.clip(np.round(mins / dmin_f32) if dmin_f32 > 0 else 0, 0, 63).astype(np.uint8)

        packed[b, 0:2] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8)
        packed[b, 2:4] = np.frombuffer(dmin_f16.tobytes(), dtype=np.uint8)

        sc_bytes = np.zeros(12, dtype=np.uint8)
        for j in range(4):
            sc_bytes[j] = sc[j] & 63
            sc_bytes[j + 4] = mn[j] & 63
        for j in range(4, 8):
            sc_bytes[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4)
            sc_bytes[j - 4] |= (sc[j] >> 4) << 6
            sc_bytes[j] |= (mn[j] >> 4) << 6
        packed[b, 4:16] = sc_bytes

        q_sub = np.zeros((8, 32), dtype=np.uint8)
        for j in range(8):
            d_eff = d_f32 * float(sc[j])
            m_eff = dmin_f32 * float(mn[j])
            if d_eff > 0.0:
                q = np.clip(np.round((sb[j] + m_eff) / d_eff), 0, 15).astype(np.uint8)
            else:
                q = np.zeros(32, dtype=np.uint8)
            q_sub[j] = q
            deq[b, j] = d_eff * q.astype(np.float32) - m_eff

        for c in range(4):
            packed[b, 16 + c * 32 : 16 + (c + 1) * 32] = (q_sub[2 * c] & 0x0F) | (
                (q_sub[2 * c + 1] & 0x0F) << 4
            )

    return packed.tobytes(), deq.reshape(rows, cols)


def run_llamacpp_muse_glimmer_gguf_suite():
    print("\n================ CROSS-VERIFICATION (LLAMA.CPP MUSE-GLIMMER GGUF v3) ================")
    cfg, hf_fp32 = build_synthetic_model(dtype=torch.float32)
    _, hf_deq = build_synthetic_model(dtype=torch.float32)
    tcfg = cfg.text_config

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        gguf_path = tmpdir / "llamacpp_muse_glimmer.gguf"
        deq_sd = export_llamacpp_muse_glimmer_gguf(cfg, hf_fp32, gguf_path, quant_mode="q8_0")
        hf_deq.load_state_dict(deq_sd, strict=True)
        print(f"  [llama.cpp gguf] wrote {gguf_path.name} (pre-centered norms + interleaved RoPE + q_norm/k_norm)")

        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        hf_logits_steps = []
        with torch.no_grad():
            hf_out = hf_deq(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=True)
            l0 = hf_out.logits[0, -1].float().numpy()
            hf_logits_steps.append(l0)
            past_kv = hf_out.past_key_values
            tok = int(np.argmax(l0))
            for _ in range(4):
                step_out = hf_deq(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                lt = step_out.logits[0, -1].float().numpy()
                hf_logits_steps.append(lt)
                past_kv = step_out.past_key_values
                tok = int(np.argmax(lt))

        out_bin = tmpdir / "lcpp_logits.bin"
        run_verify([
            "--model", str(gguf_path),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "4",
            "--output", str(out_bin),
        ])
        rust_logits = np.fromfile(out_bin, dtype=np.float32).reshape(5, tcfg.vocab_size)
        for s in range(5):
            label = "llama.cpp gguf prefill" if s == 0 else f"llama.cpp gguf decode step {s - 1}"
            check_close(label, hf_logits_steps[s], rust_logits[s], atol=2e-2, min_cos=0.998)
            assert int(np.argmax(hf_logits_steps[s])) == int(np.argmax(rust_logits[s]))


def run_gguf_q4k_parity_suite():
    """End-to-end cross-verification of GGML Q4_K (ggml_type=12) standalone llama.cpp GGUF."""
    print("\n================ CROSS-VERIFICATION (LLAMA.CPP GGUF v3 Q4_K) ================")
    torch.manual_seed(99)
    text_cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hidden_activation="silu",
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=4,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
    )
    vision_cfg = MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        patch_temporal=2,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        max_position_embeddings=16,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
        layer_types=["window_attention", "full_attention"],
    )
    cfg = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=100,
        video_token_id=101,
        out_hidden_size=128,
        projector_hidden_size=48,
        projector_hidden_act="gelu",
    )
    hf_fp32 = MuseGlimmerForConditionalGeneration(cfg).eval()
    hf_deq = MuseGlimmerForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in hf_fp32.named_parameters():
            if "weight" in name and p.ndim == 1:
                p.uniform_(-0.2, 0.2)
            elif "bias" in name:
                p.uniform_(-0.1, 0.1)
            else:
                p.normal_(0.0, 0.05)

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        gguf_path = tmpdir / "llamacpp_muse_glimmer_q4_k.gguf"
        deq_sd = export_llamacpp_muse_glimmer_gguf(cfg, hf_fp32, gguf_path, quant_mode="q4_k")
        hf_deq.load_state_dict(deq_sd, strict=True)
        print(f"  [llama.cpp Q4_K] wrote {gguf_path.name} ({gguf_path.stat().st_size / 1024:.1f} KB)")

        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        hf_logits_steps = []
        with torch.no_grad():
            hf_out = hf_deq(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=True)
            l0 = hf_out.logits[0, -1].float().numpy()
            hf_logits_steps.append(l0)
            past_kv = hf_out.past_key_values
            tok = int(np.argmax(l0))
            for _ in range(4):
                step_out = hf_deq(
                    input_ids=torch.tensor([[tok]], dtype=torch.long),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                lt = step_out.logits[0, -1].float().numpy()
                hf_logits_steps.append(lt)
                past_kv = step_out.past_key_values
                tok = int(np.argmax(lt))

        out_bin = tmpdir / "q4k_logits.bin"
        run_verify([
            "--model", str(gguf_path),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "4",
            "--output", str(out_bin),
        ])
        rust_logits = np.fromfile(out_bin, dtype=np.float32).reshape(5, text_cfg.vocab_size)
        for s in range(5):
            label = "llama.cpp Q4_K prefill" if s == 0 else f"llama.cpp Q4_K decode step {s - 1}"
            check_close(label, hf_logits_steps[s], rust_logits[s], atol=2e-2, min_cos=0.995)
            assert int(np.argmax(hf_logits_steps[s])) == int(np.argmax(rust_logits[s]))


def export_llamacpp_mmproj_gguf(
    cfg: MuseGlimmerConfig,
    hf_model: MuseGlimmerForConditionalGeneration,
    out_path: Path,
    quant_mode: str = "q8_0",
) -> dict[str, torch.Tensor]:
    """Export a separate llama.cpp `muse-glimmer-1.5` mmproj GGUF (`general.architecture="clip"`,
    `general.type="mmproj"`, split 4D `v.patch_embd.weight` + `.1`, and `mm.0`/`mm.1`/`mm.2`)."""
    vcfg = cfg.vision_config
    tcfg = cfg.text_config
    alignment = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_kv_str(k: str, v: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    def pack_kv_u32(k: str, v: int) -> bytes:
        return pack_str(k) + struct.pack("<II", 4, int(v))

    def pack_kv_f32(k: str, v: float) -> bytes:
        return pack_str(k) + struct.pack("<If", 6, float(v))

    def pack_kv_bool(k: str, v: bool) -> bytes:
        return pack_str(k) + struct.pack("<IB", 7, 1 if v else 0)

    kvs = [
        pack_kv_str("general.architecture", "clip"),
        pack_kv_str("general.type", "mmproj"),
        pack_kv_u32("general.alignment", alignment),
        pack_kv_bool("clip.has_vision_encoder", True),
        pack_kv_u32("clip.vision.projection_dim", tcfg.hidden_size),
        pack_kv_u32("clip.vision.patch_size", vcfg.patch_size),
        pack_kv_u32("clip.vision.embedding_length", vcfg.hidden_size),
        pack_kv_u32("clip.vision.feed_forward_length", vcfg.intermediate_size),
        pack_kv_u32("clip.vision.block_count", vcfg.num_hidden_layers),
        pack_kv_u32("clip.vision.attention.head_count", vcfg.num_attention_heads),
        pack_kv_str("clip.vision.projector_type", "muse-glimmer-1.5"),
        pack_kv_f32("clip.vision.attention.layer_norm_epsilon", vcfg.layer_norm_eps),
        pack_kv_u32("clip.vision.spatial_merge_size", vcfg.merge_size),
        pack_kv_f32("muse.vision.rope_theta", vcfg.rope_parameters["rope_theta"]),
        # Intentionally omit pos_emb_height to test inferring pos_side from v.position_embd.weight
        pack_kv_str("muse.vision.layer_types_unused", "placeholder"),
    ]
    # Add layer_types so synthetic 2-layer ViT matches exact window/full pattern
    lt_vals = list(vcfg.layer_types)
    lt_kv = pack_str("muse.vision.layer_types") + struct.pack("<IIQ", 9, 8, len(lt_vals))
    for s in lt_vals:
        lt_kv += pack_str(s)
    kvs[-1] = lt_kv

    tensor_entries = []
    payloads = []
    deq_sd = {}
    cur_off = 0

    def add_tensor(gname: str, arr: np.ndarray, ggml_type: int, raw_b: bytes):
        nonlocal cur_off
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            payloads.append(b"\x00" * pad)
            cur_off += pad
        ggml_dims = list(reversed(arr.shape))
        tensor_entries.append((gname, ggml_dims, ggml_type, cur_off))
        payloads.append(raw_b)
        cur_off += len(raw_b)

    for hf_name, param in hf_model.state_dict().items():
        if not (
            hf_name.startswith("model.vision_tower.")
            or hf_name.startswith("model.vision_adapter.")
            or hf_name.startswith("model.vision_projection.")
        ):
            continue
        arr = np.ascontiguousarray(param.detach().cpu().float().numpy())

        if hf_name == "model.vision_tower.patch_embedder.patch_embedding.weight":
            # Split [v_hidden, 2 * 3 * ps * ps] -> two 4D F32 tensors [v_hidden, 3, ps, ps]
            ps = vcfg.patch_size
            v_hidden = arr.shape[0]
            frame_dim = 3 * ps * ps
            assert arr.shape[1] == 2 * frame_dim
            w0 = np.ascontiguousarray(arr[:, :frame_dim].reshape(v_hidden, 3, ps, ps))
            w1 = np.ascontiguousarray(arr[:, frame_dim:].reshape(v_hidden, 3, ps, ps))
            add_tensor("v.patch_embd.weight", w0, 0, w0.tobytes())
            add_tensor("v.patch_embd.weight.1", w1, 0, w1.tobytes())
            deq_sd[hf_name] = torch.from_numpy(arr)
            continue

        if hf_name == "model.vision_adapter.fc1.weight":
            gguf_name = "mm.0.weight"
        elif hf_name == "model.vision_adapter.fc2.weight":
            gguf_name = "mm.1.weight"
        elif hf_name == "model.vision_projection.weight":
            gguf_name = "mm.2.weight"
        else:
            gguf_name = hf_name_to_gguf(hf_name)

        # Match llama.cpp `conversion/muse_glimmer.py`: unpermute vision q_proj / k_proj
        # (both weights and biases) from rotate_half (NeoX) to interleaved (NORM) RoPE.
        is_vis_qk = ".attn.q_proj." in hf_name or ".attn.k_proj." in hf_name
        n_vheads = vcfg.num_attention_heads
        export_arr = arr
        if is_vis_qk:
            if arr.ndim == 2:
                d1, d2 = arr.shape
                export_arr = np.ascontiguousarray(
                    arr.reshape(n_vheads, 2, d1 // n_vheads // 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)
                )
            elif arr.ndim == 1:
                (d1,) = arr.shape
                export_arr = np.ascontiguousarray(
                    arr.reshape(n_vheads, 2, d1 // n_vheads // 2).transpose(0, 2, 1).reshape(d1)
                )

        use_quant = (
            export_arr.ndim == 2
            and export_arr.shape[1] % 32 == 0
            and export_arr.size >= 1024
            and "position_embedding_table" not in hf_name
        )
        if use_quant and quant_mode == "q8_0":
            raw_b, deq_arr = quantize_ggml_q8_0(export_arr)
            ggml_type = 8
        else:
            raw_b = export_arr.tobytes()
            deq_arr = export_arr
            ggml_type = 0

        # Invert permutation for HF dequant reference
        hf_deq_arr = deq_arr
        if is_vis_qk:
            if deq_arr.ndim == 2:
                d1, d2 = deq_arr.shape
                hf_deq_arr = np.ascontiguousarray(
                    deq_arr.reshape(n_vheads, d1 // n_vheads // 2, 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)
                )
            elif deq_arr.ndim == 1:
                (d1,) = deq_arr.shape
                hf_deq_arr = np.ascontiguousarray(
                    deq_arr.reshape(n_vheads, d1 // n_vheads // 2, 2).transpose(0, 2, 1).reshape(d1)
                )

        deq_sd[hf_name] = torch.from_numpy(hf_deq_arr)
        add_tensor(gguf_name, export_arr, ggml_type, raw_b)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensor_entries), len(kvs))
    for kv in kvs:
        buf += kv
    for gname, gdims, gtype, goff in tensor_entries:
        buf += pack_str(gname)
        buf += struct.pack("<I", len(gdims))
        for d in gdims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, goff)

    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    if hdr_pad:
        buf += b"\x00" * hdr_pad
    for p in payloads:
        buf += p

    out_path.write_bytes(buf)
    return deq_sd


def run_llamacpp_mmproj_parity_suite():
    """Cross-verify split llama.cpp text GGUF + mmproj GGUF (both --mmproj and folder discovery)."""
    print("\n================ CROSS-VERIFICATION (LLAMA.CPP SPLIT TEXT + MMPROJ GGUF) ================")
    cfg, hf_fp32 = build_synthetic_model(dtype=torch.float32)
    _, hf_deq = build_synthetic_model(dtype=torch.float32)
    tcfg = cfg.text_config
    vcfg = cfg.vision_config
    patch_dim = vcfg.patch_temporal * 3 * vcfg.patch_size * vcfg.patch_size

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        model_dir = tmpdir / "split_dir"
        model_dir.mkdir()
        # Deliberately name text model before mmproj alphabetically (like real Muse-Glimmer + mmproj)
        text_gguf = model_dir / "Muse-Glimmer-Q8_0.gguf"
        mmproj_gguf = model_dir / "mmproj-Q8_0.gguf"

        text_deq = export_llamacpp_muse_glimmer_gguf(cfg, hf_fp32, text_gguf, quant_mode="q8_0")
        vis_deq = export_llamacpp_mmproj_gguf(cfg, hf_fp32, mmproj_gguf, quant_mode="q8_0")
        merged_sd = dict(text_deq)
        merged_sd.update(vis_deq)
        hf_deq.load_state_dict(merged_sd, strict=True)
        print(
            f"  [split mmproj] wrote {text_gguf.name} ({text_gguf.stat().st_size / 1024:.1f} KB) + "
            f"{mmproj_gguf.name} ({mmproj_gguf.stat().st_size / 1024:.1f} KB)"
        )

        # 1. Text parity when loaded via folder discovery (proving mmproj doesn't overwrite architecture)
        prompt_ids = [1, 15, 42, 7, 88, 23, 64]
        with torch.no_grad():
            hf_text_l0 = hf_deq(input_ids=torch.tensor([prompt_ids], dtype=torch.long)).logits[0, -1].float().numpy()
        out_text = tmpdir / "split_text.bin"
        run_verify([
            "--model", str(model_dir),
            "--mode", "text",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "0",
            "--output", str(out_text),
        ])
        rust_text_l0 = np.fromfile(out_text, dtype=np.float32)
        check_close("split dir text prefill", hf_text_l0, rust_text_l0, atol=2e-2, min_cos=0.998)
        assert int(np.argmax(hf_text_l0)) == int(np.argmax(rust_text_l0))

        # 2. Vision parity via explicit --mmproj AND via folder discovery (split 4D patch_embd + mm.0/1/2)
        torch.manual_seed(123)
        img_grid = torch.tensor([[1, 6, 8]], dtype=torch.long)
        img_pixels = torch.randn(48, patch_dim, dtype=torch.float32)
        with torch.no_grad():
            hf_img_feats = hf_deq.get_image_features(
                pixel_values=img_pixels,
                image_grid_thw=img_grid,
            ).pooler_output[0].float().numpy()

        in_pix = tmpdir / "split_pixels.bin"
        img_pixels.numpy().astype(np.float32).tofile(in_pix)
        for label, extra_args in [
            ("explicit --mmproj", ["--model", str(text_gguf), "--mmproj", str(mmproj_gguf)]),
            ("folder auto-discovery", ["--model", str(model_dir)]),
        ]:
            out_vis = tmpdir / f"split_vis_{label.replace(' ', '_')}.bin"
            run_verify(extra_args + [
                "--mode", "vision",
                "--input", str(in_pix),
                "--grid", "1,6,8",
                "--output", str(out_vis),
            ])
            rust_feats = np.fromfile(out_vis, dtype=np.float32).reshape(12, tcfg.hidden_size)
            check_close(f"split mmproj vision ({label})", hf_img_feats, rust_feats, atol=5e-2, min_cos=0.998)

        # 3. Multimodal Image + Text prefill with --mmproj
        mm_ids = [1, 10, 20] + [cfg.image_token_id] * 12 + [30, 40]
        with torch.no_grad():
            hf_mm_logits = hf_deq(
                input_ids=torch.tensor([mm_ids], dtype=torch.long),
                pixel_values=img_pixels,
                image_grid_thw=img_grid,
                use_cache=True,
            ).logits[0, -1].float().numpy()
            pre_emb = hf_deq.model.language_model.embed_tokens(torch.tensor([[1, 10, 20]])).squeeze(0).float().numpy()
            suf_emb = hf_deq.model.language_model.embed_tokens(torch.tensor([[30, 40]])).squeeze(0).float().numpy()

        combined = np.ascontiguousarray(np.concatenate([pre_emb, rust_feats, suf_emb], axis=0), dtype=np.float32)
        in_mm = tmpdir / "split_mm_embeds.bin"
        out_mm = tmpdir / "split_mm_logits.bin"
        combined.tofile(in_mm)
        run_verify([
            "--model", str(text_gguf),
            "--mmproj", str(mmproj_gguf),
            "--mode", "prefill-embed",
            "--input", str(in_mm),
            "--decode-steps", "0",
            "--output", str(out_mm),
        ])
        rust_mm_logits = np.fromfile(out_mm, dtype=np.float32)
        check_close("split mmproj image+text prefill", hf_mm_logits, rust_mm_logits, atol=2e-2, min_cos=0.998)
        assert int(np.argmax(hf_mm_logits)) == int(np.argmax(rust_mm_logits))


def build_synthetic_dflash2_drafter(target_cfg, dtype: torch.dtype = torch.float32, seed: int = 2026):
    """Build a small synthetic DFlash2DraftModel matching `target_cfg`."""
    tcfg = target_cfg.text_config
    h = tcfg.hidden_size
    inter = tcfg.intermediate_size
    vocab = tcfg.vocab_size
    num_layers = 2
    n_heads = tcfg.num_attention_heads
    n_kv = max(1, min(tcfg.num_key_value_heads * 2, n_heads))
    head_dim = tcfg.head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    target_layer_ids = [0, max(0, tcfg.num_hidden_layers - 2)]
    block_size = 5
    mask_token_id = vocab - 1
    conv_kernel_size = 2
    conv_group_size = 16 if h % 16 == 0 else max(1, h // 2)
    n_groups = h // conv_group_size
    conv_delta_dim = n_groups * conv_kernel_size
    selector_rank = 32
    selector_top_k = 8

    draft_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": float(tcfg.rms_norm_eps),
        "rope_parameters": {
            "rope_theta": float(tcfg.rope_parameters["rope_theta"]),
            "rope_type": "default",
        },
        "vocab_size": vocab,
        "max_position_embeddings": 1024,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": tcfg.num_hidden_layers,
        "bos_token_id": tcfg.bos_token_id,
        "eos_token_id": [tcfg.eos_token_id],
        "pad_token_id": tcfg.pad_token_id,
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": mask_token_id,
            "target_layer_ids": target_layer_ids,
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
        },
        "sliding_window": int(tcfg.sliding_window),
        "use_sliding_window": True,
        "max_window_layers": num_layers,
        "layer_types": ["sliding_attention"] * num_layers,
        "use_cache": False,
    }

    gen = torch.Generator().manual_seed(seed)

    def randn(shape, std=0.05):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(dtype)

    sd: dict[str, torch.Tensor] = {}
    sd["fc.weight"] = randn((h, len(target_layer_ids) * h), 0.05)
    sd["hidden_norm.weight"] = (1.0 + randn((h,), 0.05).float()).to(dtype)
    sd["norm.weight"] = (1.0 + randn((h,), 0.05).float()).to(dtype)

    for l in range(num_layers):
        sd[f"layers.{l}.input_layernorm.weight"] = (1.0 + randn((h,), 0.05).float()).to(dtype)
        sd[f"layers.{l}.post_attention_layernorm.weight"] = (1.0 + randn((h,), 0.05).float()).to(dtype)
        sd[f"layers.{l}.self_attn.q_norm.weight"] = (1.0 + randn((head_dim,), 0.05).float()).to(dtype)
        sd[f"layers.{l}.self_attn.k_norm.weight"] = (1.0 + randn((head_dim,), 0.05).float()).to(dtype)
        sd[f"layers.{l}.self_attn.q_proj.weight"] = randn((q_dim, h), 0.05)
        sd[f"layers.{l}.self_attn.k_proj.weight"] = randn((kv_dim, h), 0.05)
        sd[f"layers.{l}.self_attn.v_proj.weight"] = randn((kv_dim, h), 0.05)
        sd[f"layers.{l}.self_attn.o_proj.weight"] = randn((h, q_dim), 0.05)
        sd[f"layers.{l}.mlp.gate_proj.weight"] = randn((inter, h), 0.05)
        sd[f"layers.{l}.mlp.up_proj.weight"] = randn((inter, h), 0.05)
        sd[f"layers.{l}.mlp.down_proj.weight"] = randn((h, inter), 0.05)

        bk = torch.zeros((2, conv_kernel_size, h), dtype=torch.float32)
        bk[:, 0, :] = 1.0
        bk[:, 1, :] = 0.08
        for cname in ("attn_conv", "mlp_conv"):
            sd[f"layers.{l}.{cname}.base_kernel"] = bk.clone().to(dtype)
            sd[f"layers.{l}.{cname}.kernel_projection.weight"] = randn((2 * conv_delta_dim, h), 0.02)

    sd["candidate_selector.hidden_projection.weight"] = randn((selector_rank, h), 0.05)
    sd["candidate_selector.predecessor_codebook"] = randn((vocab, selector_rank), 0.05)
    sd["candidate_selector.successor_codebook"] = randn((vocab, selector_rank), 0.05)
    return draft_cfg, sd


def _pt_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * w.float()


def _pt_apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [seq, heads, head_dim]
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / head_dim))
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).float()[:, None, :]
    sin = torch.sin(angles).float()[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def _pt_grouped_conv(x: torch.Tensor, base_kernel: torch.Tensor, delta: torch.Tensor, group_size: int, kernel_size: int) -> torch.Tensor:
    # x: [B, H], base_kernel: [K, H] (per-channel, delta [B, K, G]) or [G, K] (per-group, delta [B, G, K])
    B, H = x.shape
    G = H // group_size
    out = torch.zeros_like(x)
    per_ch = (base_kernel.shape == (kernel_size, H))
    d = delta.view(B, kernel_size, G) if per_ch else delta.view(B, G, kernel_size)
    for t in range(B):
        for j in range(kernel_size):
            if t >= j:
                b = base_kernel[j] if per_ch else base_kernel[:, j].repeat_interleave(group_size)
                dj = d[t, j, :] if per_ch else d[t, :, j]
                coeff = b + dj.repeat_interleave(group_size)
                out[t] = out[t] + coeff * x[t - j]
    return out


def reference_dflash2_draft(target_model, draft_cfg: dict, draft_sd: dict[str, torch.Tensor], prompt_ids: list[int]):
    """Pure PyTorch reference forward pass for DFlash2DraftModel matching Muse-Glimmer."""
    tcfg = target_model.config.text_config
    df = draft_cfg["dflash_config"]
    h = draft_cfg["hidden_size"]
    n_heads = draft_cfg["num_attention_heads"]
    n_kv = draft_cfg["num_key_value_heads"]
    head_dim = draft_cfg["head_dim"]
    gqa_group = n_heads // n_kv
    eps = draft_cfg["rms_norm_eps"]
    theta = draft_cfg["rope_parameters"]["rope_theta"]
    sw = draft_cfg["sliding_window"]
    block_size = df["block_size"]
    mask_id = df["mask_token_id"]
    target_layer_ids = df["target_layer_ids"]
    conv_k = df["conv_kernel_size"]
    conv_g = df["conv_group_size"]
    top_k = df["selector_top_k"]

    with torch.no_grad():
        # 1. Target prefill capturing exact post-layer hidden states at `target_layer_ids`
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for tid in set(target_layer_ids):
            def _make_hook(layer_idx: int):
                def _hook(_mod, _inp, output):
                    h_out = output[0] if isinstance(output, tuple) else output
                    captured[layer_idx] = h_out[0].detach().float()
                return _hook
            hooks.append(
                target_model.model.language_model.layers[tid].register_forward_hook(_make_hook(tid))
            )
        try:
            out = target_model(
                input_ids=torch.tensor([prompt_ids], dtype=torch.long),
                use_cache=False,
            )
        finally:
            for hk in hooks:
                hk.remove()
        anchor_tok = int(torch.argmax(out.logits[0, -1]).item())
        ctx_len = len(prompt_ids)
        tapped = [captured[tid] for tid in target_layer_ids]
        ctx_raw = torch.cat(tapped, dim=-1)  # [ctx_len, M * H]

        # 2. Target feature fusion: fc + hidden_norm
        ctx_proj = _pt_rmsnorm(ctx_raw @ draft_sd["fc.weight"].float().T, draft_sd["hidden_norm.weight"], eps)

        # 3. Anchor + [MASK] block embeddings via raw embed_tokens lookup (no weightless RMSNorm)
        block_ids = [anchor_tok] + [mask_id] * (block_size - 1)
        x = torch.nn.functional.embedding(
            torch.tensor(block_ids, dtype=torch.long),
            target_model.model.language_model.embed_tokens.weight.float(),
        )

        ctx_pos = torch.arange(0, ctx_len, dtype=torch.long)
        blk_pos = torch.arange(ctx_len, ctx_len + block_size, dtype=torch.long)
        scale = 1.0 / (head_dim ** 0.5)

        # 4. Draft layers
        for l in range(draft_cfg["num_hidden_layers"]):
            wk = draft_sd[f"layers.{l}.self_attn.k_proj.weight"].float()
            wv = draft_sd[f"layers.{l}.self_attn.v_proj.weight"].float()
            wq = draft_sd[f"layers.{l}.self_attn.q_proj.weight"].float()
            wo = draft_sd[f"layers.{l}.self_attn.o_proj.weight"].float()
            q_norm_w = draft_sd[f"layers.{l}.self_attn.q_norm.weight"]
            k_norm_w = draft_sd[f"layers.{l}.self_attn.k_norm.weight"]

            k_ctx = (ctx_proj @ wk.T).view(ctx_len, n_kv, head_dim)
            v_ctx = (ctx_proj @ wv.T).view(ctx_len, n_kv, head_dim)
            k_ctx = _pt_apply_neox_rope(_pt_rmsnorm(k_ctx, k_norm_w, eps), ctx_pos, theta)

            u = _pt_rmsnorm(x, draft_sd[f"layers.{l}.input_layernorm.weight"], eps)
            attn_delta = None
            if f"layers.{l}.attn_conv.base_kernel" in draft_sd:
                bk_a = draft_sd[f"layers.{l}.attn_conv.base_kernel"].float()
                attn_delta = u @ draft_sd[f"layers.{l}.attn_conv.kernel_projection.weight"].float().T
                half_d = attn_delta.shape[-1] // 2
                u = _pt_grouped_conv(u, bk_a[0], attn_delta[:, :half_d], conv_g, conv_k)
            q = (u @ wq.T).view(block_size, n_heads, head_dim)
            k_blk = (u @ wk.T).view(block_size, n_kv, head_dim)
            v_blk = (u @ wv.T).view(block_size, n_kv, head_dim)
            q = _pt_apply_neox_rope(_pt_rmsnorm(q, q_norm_w, eps), blk_pos, theta)
            k_blk = _pt_apply_neox_rope(_pt_rmsnorm(k_blk, k_norm_w, eps), blk_pos, theta)

            attn_out = torch.zeros((block_size, n_heads, head_dim), dtype=torch.float32)
            for t in range(block_size):
                q_pos = ctx_len + t
                k_start = max(0, q_pos - sw + 1)
                k_all = torch.cat([k_ctx[k_start:ctx_len], k_blk], dim=0)
                v_all = torch.cat([v_ctx[k_start:ctx_len], v_blk], dim=0)
                for head in range(n_heads):
                    kv_h = head // gqa_group
                    scores = (q[t, head] @ k_all[:, kv_h].T) * scale
                    probs = torch.softmax(scores, dim=-1)
                    attn_out[t, head] = probs @ v_all[:, kv_h]

            proj_out = attn_out.reshape(block_size, n_heads * head_dim) @ wo.T
            if attn_delta is not None:
                bk_a = draft_sd[f"layers.{l}.attn_conv.base_kernel"].float()
                half_d = attn_delta.shape[-1] // 2
                proj_out = _pt_grouped_conv(proj_out, bk_a[1], attn_delta[:, half_d:], conv_g, conv_k)
            x = x + proj_out

            z = _pt_rmsnorm(x, draft_sd[f"layers.{l}.post_attention_layernorm.weight"], eps)
            mlp_delta = None
            if f"layers.{l}.mlp_conv.base_kernel" in draft_sd:
                bk_m = draft_sd[f"layers.{l}.mlp_conv.base_kernel"].float()
                mlp_delta = z @ draft_sd[f"layers.{l}.mlp_conv.kernel_projection.weight"].float().T
                half_d = mlp_delta.shape[-1] // 2
                z = _pt_grouped_conv(z, bk_m[0], mlp_delta[:, :half_d], conv_g, conv_k)
            mg = z @ draft_sd[f"layers.{l}.mlp.gate_proj.weight"].float().T
            mu = z @ draft_sd[f"layers.{l}.mlp.up_proj.weight"].float().T
            md = (torch.nn.functional.silu(mg) * mu) @ draft_sd[f"layers.{l}.mlp.down_proj.weight"].float().T
            if mlp_delta is not None:
                bk_m = draft_sd[f"layers.{l}.mlp_conv.base_kernel"].float()
                half_d = mlp_delta.shape[-1] // 2
                md = _pt_grouped_conv(md, bk_m[1], mlp_delta[:, half_d:], conv_g, conv_k)
            x = x + md

        final_h = _pt_rmsnorm(x, draft_sd["norm.weight"], eps)
        lm_w = target_model.lm_head.weight.float()
        logits = final_h[1:] @ lm_w.T
        out_mult = float(draft_cfg.get("output_multiplier", 1.0))
        softcap = float(draft_cfg.get("final_logit_softcapping", 0.0))
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits * (out_mult / softcap))
        elif out_mult != 1.0:
            logits = logits * out_mult

        # 5. CandidateSelector
        gate = final_h[1:] @ draft_sd["candidate_selector.hidden_projection.weight"].float().T
        pred_cb = draft_sd["candidate_selector.predecessor_codebook"].float()
        succ_cb = draft_sd["candidate_selector.successor_codebook"].float()
        selected = []
        prev_tok = anchor_tok
        for t in range(block_size - 1):
            vals, idxs = torch.topk(logits[t], k=min(top_k, logits.shape[-1]))
            q_vec = pred_cb[prev_tok] * gate[t]
            pair_scores = vals + (succ_cb[idxs] @ q_vec)
            best = int(idxs[int(torch.argmax(pair_scores).item())].item())
            selected.append(best)
            prev_tok = best

        return logits.numpy(), selected


def reference_dflash2_draft_multistep(
    target_model,
    draft_cfg: dict,
    draft_sd: dict[str, torch.Tensor],
    prompt_ids: list[int],
    steps: int,
):
    """Run `steps` consecutive greedy target steps, returning `(logits, selected)` per step."""
    seq = list(prompt_ids)
    results = []
    with torch.no_grad():
        for _ in range(steps):
            logits, selected = reference_dflash2_draft(target_model, draft_cfg, draft_sd, seq)
            results.append((logits, selected))
            out = target_model(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False)
            seq.append(int(torch.argmax(out.logits[0, -1]).item()))
    return results


def export_dflash2_hf(out_dir: Path, draft_cfg: dict, draft_sd: dict[str, torch.Tensor], dtype: torch.dtype):
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(draft_cfg, indent=2))
    cast_sd = {k: v.to(dtype).contiguous() for k, v in draft_sd.items()}
    save_file(cast_sd, str(out_dir / "model.safetensors"))


def _draft_hf_name_to_gguf(name: str) -> str:
    if name == "fc.weight":
        return "fc.weight"
    if name == "hidden_norm.weight":
        return "enc.output_norm.weight"
    if name == "norm.weight":
        return "output_norm.weight"
    if name == "candidate_selector.hidden_projection.weight":
        return "selector_hidden.weight"
    if name == "candidate_selector.predecessor_codebook":
        return "selector_predecessor.weight"
    if name == "candidate_selector.successor_codebook":
        return "selector_successor.weight"
    if name.startswith("layers."):
        parts = name.split(".", 2)
        l = parts[1]
        suf = parts[2]
        m = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "attn_conv.base_kernel": "attn_conv_base",
            "attn_conv.kernel_projection.weight": "attn_conv_proj.weight",
            "mlp_conv.base_kernel": "ffn_conv_base",
            "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
        }
        if suf in m:
            return f"blk.{l}.{m[suf]}"
    return name


def export_dflash2_gguf(
    out_path: Path,
    draft_cfg: dict,
    draft_sd: dict[str, torch.Tensor],
    quant_mode: str,
) -> dict[str, torch.Tensor]:
    """Export a standalone GGUF v3 DFlash2DraftModel with embedded `dflash.*` metadata."""
    alignment = 32
    df = draft_cfg["dflash_config"]

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_kv_str(k: str, v: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    def pack_kv_u32(k: str, v: int) -> bytes:
        return pack_str(k) + struct.pack("<II", 4, v)

    def pack_kv_f32(k: str, v: float) -> bytes:
        return pack_str(k) + struct.pack("<If", 6, v)

    def pack_kv_bool(k: str, v: bool) -> bytes:
        return pack_str(k) + struct.pack("<IB", 7, 1 if v else 0)

    def pack_kv_u32_arr(k: str, vals: list[int]) -> bytes:
        return pack_str(k) + struct.pack("<IIQ", 9, 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)

    def pack_kv_str_arr(k: str, vals: list[str]) -> bytes:
        buf = pack_str(k) + struct.pack("<IIQ", 9, 8, len(vals))
        for s in vals:
            buf += pack_str(s)
        return buf

    kvs = [
        pack_kv_str("general.architecture", "dflash2"),
        pack_kv_u32("general.alignment", alignment),
        pack_kv_u32("dflash2.vocab_size", draft_cfg["vocab_size"]),
        pack_kv_u32("dflash2.embedding_length", draft_cfg["hidden_size"]),
        pack_kv_u32("dflash2.feed_forward_length", draft_cfg["intermediate_size"]),
        pack_kv_u32("dflash2.block_count", draft_cfg["num_hidden_layers"]),
        pack_kv_u32("dflash2.attention.head_count", draft_cfg["num_attention_heads"]),
        pack_kv_u32("dflash2.attention.head_count_kv", draft_cfg["num_key_value_heads"]),
        pack_kv_u32("dflash2.attention.key_length", draft_cfg["head_dim"]),
        pack_kv_u32("dflash2.context_length", draft_cfg["max_position_embeddings"]),
        pack_kv_f32("dflash2.attention.layer_norm_rms_epsilon", draft_cfg["rms_norm_eps"]),
        pack_kv_f32("dflash2.rope.freq_base", draft_cfg["rope_parameters"]["rope_theta"]),
        pack_kv_u32("dflash2.attention.sliding_window", draft_cfg["sliding_window"]),
        pack_kv_bool("dflash.use_sliding_window", bool(draft_cfg["use_sliding_window"])),
        pack_kv_str_arr("dflash.layer_types", list(draft_cfg["layer_types"])),
        pack_kv_u32("dflash.block_size", df["block_size"]),
        pack_kv_u32("dflash.mask_token_id", df["mask_token_id"]),
        pack_kv_u32("dflash.num_target_layers", draft_cfg["num_target_layers"]),
        pack_kv_u32_arr("dflash.target_layer_ids", list(df["target_layer_ids"])),
        pack_kv_u32("dflash.conv_kernel_size", df["conv_kernel_size"]),
        pack_kv_u32("dflash.conv_group_size", df["conv_group_size"]),
        pack_kv_u32("dflash.selector_rank", df["selector_rank"]),
        pack_kv_u32("dflash.selector_top_k", df["selector_top_k"]),
    ]

    tensor_entries = []
    payloads = []
    deq_sd = {}
    cur_off = 0

    for hf_name, param in draft_sd.items():
        arr = np.ascontiguousarray(param.detach().cpu().float().numpy())
        gname = _draft_hf_name_to_gguf(hf_name)
        use_quant = (
            arr.ndim == 2
            and arr.shape[1] % 32 == 0
            and arr.size >= 1024
            and "base_kernel" not in hf_name
        )
        if use_quant and quant_mode == "q8_0":
            raw_b, deq_arr = quantize_ggml_q8_0(arr)
            ggml_type = 8
        elif use_quant and quant_mode == "q4_0":
            raw_b, deq_arr = quantize_ggml_q4_0(arr)
            ggml_type = 2
        else:
            raw_b = arr.tobytes()
            deq_arr = arr
            ggml_type = 0

        deq_sd[hf_name] = torch.from_numpy(deq_arr)
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            payloads.append(b"\x00" * pad)
            cur_off += pad
        ggml_dims = list(reversed(arr.shape))
        tensor_entries.append((gname, ggml_dims, ggml_type, cur_off))
        payloads.append(raw_b)
        cur_off += len(raw_b)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensor_entries), len(kvs))
    for kv in kvs:
        buf += kv
    for gname, gdims, gtype, goff in tensor_entries:
        buf += pack_str(gname)
        buf += struct.pack("<I", len(gdims))
        for d in gdims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, goff)
    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    if hdr_pad:
        buf += b"\x00" * hdr_pad
    for p in payloads:
        buf += p
    out_path.write_bytes(buf)
    return deq_sd


def _load_dequantized_muse_dict(muse_path: Path) -> dict[str, torch.Tensor]:
    raw = muse_path.read_bytes()
    assert raw[:8] == b"MUSEBIN1"
    hdr_len = struct.unpack("<Q", raw[8:16])[0]
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    data_base = (16 + hdr_len + 63) & ~63
    sd = {}
    for name, info in hdr.items():
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        s, e = info["data_offsets"]
        payload = raw[data_base + s : data_base + e]
        if dtype == "F32":
            arr = np.frombuffer(payload, dtype=np.float32).copy().reshape(shape)
        elif dtype == "Q8_0":
            rows, cols = shape
            n_blocks = rows * (cols // 32)
            blk = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, 36)
            scales = blk[:, :4].copy().view(np.float32)
            qs = blk[:, 4:].copy().view(np.int8).astype(np.float32)
            arr = (qs * scales).reshape(shape)
        elif dtype == "Q4_0":
            rows, cols = shape
            n_blocks = rows * (cols // 32)
            blk = np.frombuffer(payload, dtype=np.uint8).reshape(n_blocks, 20)
            scales = blk[:, :4].copy().view(np.float32)
            packed = blk[:, 4:]
            lo = (packed & 0x0F).astype(np.int32) - 8
            hi = (packed >> 4).astype(np.int32) - 8
            qs = np.empty((n_blocks, 32), dtype=np.float32)
            qs[:, 0::2] = lo
            qs[:, 1::2] = hi
            arr = (qs * scales).reshape(shape)
        else:
            raise ValueError(f"unexpected dtype {dtype} in .muse")
        sd[name] = torch.from_numpy(arr)
    return sd


def run_dflash2_parity_suite():
    print("\n================ CROSS-VERIFICATION (DFLASH-2 DRAFTER: HF / MUSE / GGUF) ================")
    cfg, hf_target = build_synthetic_model(dtype=torch.float32)
    tcfg = cfg.text_config
    draft_cfg, draft_sd_f32 = build_synthetic_dflash2_drafter(cfg, dtype=torch.float32)
    block_size = draft_cfg["dflash_config"]["block_size"]
    n_pred = block_size - 1
    prompt_ids = [1, 15, 42, 7, 88, 23, 64]

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        target_dir = tmpdir / "target_hf"
        hf_target.save_pretrained(target_dir, safe_serialization=True)
        write_minimal_tokenizer(target_dir, tcfg.vocab_size, cfg.image_token_id, cfg.video_token_id)

        # Baseline greedy tokens from target model alone (no drafter)
        base_out = tmpdir / "base_spec.bin"
        run_verify([
            "--model", str(target_dir),
            "--mode", "dflash-spec",
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--decode-steps", "12",
            "--output", str(base_out),
        ])
        base_tokens = [int(x) for x in np.fromfile(base_out, dtype=np.float32)]

        # Prepare all 6 drafter formats + their exact dequantized PyTorch state dicts
        draft_hf_f32 = tmpdir / "draft_hf_f32"
        draft_hf_bf16 = tmpdir / "draft_hf_bf16"
        draft_muse_q8 = tmpdir / "draft_muse_q8"
        draft_muse_q4 = tmpdir / "draft_muse_q4"
        draft_gguf_q8 = tmpdir / "draft_q8_0.gguf"
        draft_gguf_q4 = tmpdir / "draft_q4_0.gguf"

        export_dflash2_hf(draft_hf_f32, draft_cfg, draft_sd_f32, torch.float32)
        export_dflash2_hf(draft_hf_bf16, draft_cfg, draft_sd_f32, torch.bfloat16)
        draft_sd_bf16 = {k: v.to(torch.bfloat16).float() for k, v in draft_sd_f32.items()}

        for qtype, out_d in [("q8_0", draft_muse_q8), ("q4_0", draft_muse_q4)]:
            subprocess.run(
                [str(BIN), "quantize", "--input", str(draft_hf_f32), "--output", str(out_d), "--dtype", qtype],
                capture_output=True,
                text=True,
                check=True,
            )
        draft_sd_muse_q8 = _load_dequantized_muse_dict(draft_muse_q8 / "model.muse")
        draft_sd_muse_q4 = _load_dequantized_muse_dict(draft_muse_q4 / "model.muse")
        draft_sd_gguf_q8 = export_dflash2_gguf(draft_gguf_q8, draft_cfg, draft_sd_f32, "q8_0")
        draft_sd_gguf_q4 = export_dflash2_gguf(draft_gguf_q4, draft_cfg, draft_sd_f32, "q4_0")

        cases = [
            ("HF F32", draft_hf_f32, draft_sd_f32, 1e-4),
            ("HF BF16", draft_hf_bf16, draft_sd_bf16, 2e-3),
            ("MUSE Q8_0", draft_muse_q8, draft_sd_muse_q8, 1e-1),
            ("MUSE Q4_0", draft_muse_q4, draft_sd_muse_q4, 1e-1),
            ("GGUF Q8_0", draft_gguf_q8, draft_sd_gguf_q8, 1e-1),
            ("GGUF Q4_0", draft_gguf_q4, draft_sd_gguf_q4, 1e-1),
        ]

        for label, dpath, ref_sd, atol in cases:
            pt_logits, pt_sel = reference_dflash2_draft(hf_target, draft_cfg, ref_sd, prompt_ids)
            out_draft = tmpdir / f"draft_{label.replace(' ', '_')}.bin"
            run_verify([
                "--model", str(target_dir),
                "--draft-model", str(dpath),
                "--mode", "dflash-draft",
                "--tokens", ",".join(str(x) for x in prompt_ids),
                "--output", str(out_draft),
            ])
            raw = np.fromfile(out_draft, dtype=np.float32)
            rust_logits = raw[: n_pred * tcfg.vocab_size].reshape(n_pred, tcfg.vocab_size)
            rust_sel = [int(x) for x in raw[n_pred * tcfg.vocab_size :]]
            check_close(f"dflash2 draft logits ({label})", pt_logits, rust_logits, atol=atol, min_cos=0.998)
            assert rust_sel == pt_sel, f"dflash2 CandidateSelector mismatch ({label}): rust={rust_sel} vs pt={pt_sel}"
            print(f"  [PASS] dflash2 CandidateSelector ({label}): tokens={rust_sel}")

            # Verify 100% lossless greedy speculative decoding vs non-speculative target
            out_spec = tmpdir / f"spec_{label.replace(' ', '_')}.bin"
            run_verify([
                "--model", str(target_dir),
                "--draft-model", str(dpath),
                "--mode", "dflash-spec",
                "--tokens", ",".join(str(x) for x in prompt_ids),
                "--decode-steps", "12",
                "--output", str(out_spec),
            ])
            spec_tokens = [int(x) for x in np.fromfile(out_spec, dtype=np.float32)]
            assert spec_tokens == base_tokens, (
                f"dflash2 speculative greedy mismatch ({label}): spec={spec_tokens} vs base={base_tokens}"
            )
            print(f"  [PASS] dflash2 lossless greedy decode ({label}): 12/12 tokens identical")

        # Multi-step incremental KV-cache injection + sliding-window wrap-around parity
        multi_steps = 4
        stride = n_pred * tcfg.vocab_size + n_pred
        for label, dpath, ref_sd, atol in [
            ("HF F32", draft_hf_f32, draft_sd_f32, 1e-4),
            ("GGUF Q8_0", draft_gguf_q8, draft_sd_gguf_q8, 1e-1),
        ]:
            pt_steps = reference_dflash2_draft_multistep(
                hf_target, draft_cfg, ref_sd, prompt_ids, multi_steps
            )
            out_multi = tmpdir / f"draft_multi_{label.replace(' ', '_')}.bin"
            run_verify([
                "--model", str(target_dir),
                "--draft-model", str(dpath),
                "--mode", "dflash-draft",
                "--tokens", ",".join(str(x) for x in prompt_ids),
                "--decode-steps", str(multi_steps),
                "--output", str(out_multi),
            ])
            raw = np.fromfile(out_multi, dtype=np.float32)
            assert raw.size == multi_steps * stride, f"unexpected multi-step output size {raw.size}"
            for s in range(multi_steps):
                chunk = raw[s * stride : (s + 1) * stride]
                rust_logits = chunk[: n_pred * tcfg.vocab_size].reshape(n_pred, tcfg.vocab_size)
                rust_sel = [int(x) for x in chunk[n_pred * tcfg.vocab_size :]]
                pt_logits, pt_sel = pt_steps[s]
                check_close(
                    f"dflash2 multi-step[{s}] ({label}, {DEVICE})",
                    pt_logits,
                    rust_logits,
                    atol=atol,
                    min_cos=0.998,
                )
                assert rust_sel == pt_sel, (
                    f"dflash2 multi-step[{s}] selector mismatch ({label}): rust={rust_sel} vs pt={pt_sel}"
                )
            print(f"  [PASS] dflash2 multi-step KV injection + sliding window ({label}, {multi_steps} steps)")

        # Direct CPU vs CUDA parity check when running on CUDA
        if DEVICE.startswith("cuda"):
            for label, dpath, atol in [
                ("HF F32", draft_hf_f32, 1e-3),
                ("GGUF Q4_0", draft_gguf_q4, 5e-3),
            ]:
                out_cpu = tmpdir / f"draft_cpu_{label.replace(' ', '_')}.bin"
                out_gpu = tmpdir / f"draft_gpu_{label.replace(' ', '_')}.bin"
                common_args = [
                    "--model", str(target_dir),
                    "--draft-model", str(dpath),
                    "--mode", "dflash-draft",
                    "--tokens", ",".join(str(x) for x in prompt_ids),
                    "--decode-steps", str(multi_steps),
                ]
                run_verify_on("cpu", [*common_args, "--output", str(out_cpu)])
                run_verify_on(DEVICE, [*common_args, "--output", str(out_gpu)])
                raw_cpu = np.fromfile(out_cpu, dtype=np.float32)
                raw_gpu = np.fromfile(out_gpu, dtype=np.float32)
                for s in range(multi_steps):
                    c_chunk = raw_cpu[s * stride : (s + 1) * stride]
                    g_chunk = raw_gpu[s * stride : (s + 1) * stride]
                    c_logits = c_chunk[: n_pred * tcfg.vocab_size].reshape(n_pred, tcfg.vocab_size)
                    g_logits = g_chunk[: n_pred * tcfg.vocab_size].reshape(n_pred, tcfg.vocab_size)
                    c_sel = [int(x) for x in c_chunk[n_pred * tcfg.vocab_size :]]
                    g_sel = [int(x) for x in g_chunk[n_pred * tcfg.vocab_size :]]
                    check_close(
                        f"dflash2 CPU vs {DEVICE} step[{s}] ({label})",
                        c_logits,
                        g_logits,
                        atol=atol,
                        min_cos=0.9999,
                    )
                    assert c_sel == g_sel, (
                        f"dflash2 CPU vs {DEVICE} selector mismatch step[{s}] ({label}): cpu={c_sel} vs gpu={g_sel}"
                    )
                print(f"  [PASS] dflash2 CPU vs {DEVICE} exact parity ({label}, {multi_steps} steps)")

        # Smoke test CLI `run --draft-model`
        cli_res = subprocess.run(
            [
                str(BIN), "run",
                "--device", DEVICE,
                "--model", str(target_dir),
                "--draft-model", str(draft_gguf_q8),
                "--system", "You are concise.",
                "--reasoning-effort", "low",
                "--prompt", "hello",
                "--max-tokens", "8",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"  [cli run + dflash2 gguf ({DEVICE})] succeeded (stderr tail: {cli_res.stderr.strip().splitlines()[-1]})")

        # Smoke test HTTP server (`muse-me serve`) with DFlash-2 drafter + --system + --reasoning-effort
        port = 18943
        srv = subprocess.Popen(
            [
                str(BIN), "serve",
                "--device", DEVICE,
                "--model", str(target_dir),
                "--draft-model", str(draft_gguf_q8),
                "--system", "You are concise.",
                "--reasoning-effort", "low",
                "--host", "127.0.0.1",
                "--port", str(port),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            health = None
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                        if r.status == 200:
                            health = json.loads(r.read().decode())
                            break
                except Exception:
                    time.sleep(0.1)
            assert health is not None, "muse-me serve failed to become healthy"
            assert health["status"] == "ok" and health["drafter"] is True, f"unexpected /health: {health}"
            print(f"  [GET /health (dflash2)] ok ({health})")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                models_resp = json.loads(r.read().decode())
                assert models_resp["object"] == "list"
                print(f"  [GET /v1/models (dflash2)] ok ({models_resp['data'][0]['id']})")

            req_chat = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_chat, timeout=10) as r:
                chat_resp = json.loads(r.read().decode())
                assert chat_resp["object"] == "chat.completion"
                assert len(chat_resp["choices"]) == 1
                print(f"  [POST /v1/chat/completions (dflash2)] ok (usage={chat_resp['usage']})")

            req_stream = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                    "max_tokens": 4,
                    "stream": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_stream, timeout=10) as r:
                sse = r.read().decode()
                assert "chat.completion.chunk" in sse and "data: [DONE]" in sse
                print("  [POST /v1/chat/completions stream=true (dflash2)] ok (SSE received [DONE])")

            req_comp = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "prompt": "hello",
                    "max_tokens": 4,
                    "temperature": 0.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_comp, timeout=10) as r:
                comp_resp = json.loads(r.read().decode())
                assert comp_resp["object"] == "text_completion"
                print(f"  [POST /v1/completions (dflash2)] ok (usage={comp_resp['usage']})")
        finally:
            srv.terminate()
            srv.wait(timeout=5)


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description="Cross-verify muse-me against official HuggingFace Transformers.")
    parser.add_argument("--device", default="cpu", help="Target device: cpu or cuda:0 (default: cpu)")
    parser.add_argument("--skip-build", action="store_true", help="Skip cargo build --release")
    parser.add_argument("--only-dflash", action="store_true", help="Run only the DFlash-2 drafter parity suite")
    args = parser.parse_args()
    DEVICE = args.device

    if not args.skip_build:
        cmd = ["cargo", "build", "--release"]
        if DEVICE.startswith("cuda"):
            cmd.extend(["--features", "cuda"])
        print(f"Building muse-me ({' '.join(cmd)})...")
        subprocess.run(cmd, cwd=ROOT, check=True)

    if args.only_dflash:
        run_dflash2_parity_suite()
        print(f"\nDFLASH-2 CROSS-VERIFICATION SUITE ON {DEVICE.upper()} PASSED!")
        return

    run_parity_suite(torch.float32, atol=1e-4)
    run_parity_suite(torch.bfloat16, atol=3e-2)
    run_quantized_parity_suite("q8_0", fp32_min_cos=0.998)
    run_quantized_parity_suite("q4_0", fp32_min_cos=0.90)
    run_gguf_parity_suite("q8_0")
    run_gguf_parity_suite("q4_0")
    run_llamacpp_muse_glimmer_gguf_suite()
    run_llamacpp_mmproj_parity_suite()
    run_gguf_q4k_parity_suite()
    run_dflash2_parity_suite()
    print(f"\nALL CROSS-VERIFICATION SUITES ON {DEVICE.upper()} PASSED!")


if __name__ == "__main__":
    main()
