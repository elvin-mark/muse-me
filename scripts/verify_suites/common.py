"""Shared synthetic model builders, verification helpers, and .muse dequantization."""

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

ROOT = Path(__file__).resolve().parent.parent.parent
BIN = ROOT / "target" / "release" / "muse-me"

_DEVICE = "cpu"


def get_device() -> str:
    return _DEVICE


def set_device(device: str) -> None:
    global _DEVICE
    _DEVICE = device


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



def run_verify_on(device: str, args: list[str]):
    res = subprocess.run([str(BIN), "verify", "--device", device, *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"muse-me verify ({device}) failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def run_verify(args: list[str]):
    run_verify_on(_DEVICE, args)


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



def load_dequantized_muse_dict(muse_path: Path) -> dict[str, torch.Tensor]:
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


