"""DFlash-2 drafter PyTorch reference, exporters, multi-step KV & CUDA parity, and server tests."""

import json
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .common import (
    BIN,
    build_synthetic_model,
    check_close,
    get_device,
    load_dequantized_muse_dict,
    run_verify,
    run_verify_on,
    write_minimal_tokenizer,
)
from .gguf_export import quantize_ggml_q4_0, quantize_ggml_q8_0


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
        draft_sd_muse_q8 = load_dequantized_muse_dict(draft_muse_q8 / "model.muse")
        draft_sd_muse_q4 = load_dequantized_muse_dict(draft_muse_q4 / "model.muse")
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
                    f"dflash2 multi-step[{s}] ({label}, {get_device()})",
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
        if get_device().startswith("cuda"):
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
                run_verify_on(get_device(), [*common_args, "--output", str(out_gpu)])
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
                        f"dflash2 CPU vs {get_device()} step[{s}] ({label})",
                        c_logits,
                        g_logits,
                        atol=atol,
                        min_cos=0.9999,
                    )
                    assert c_sel == g_sel, (
                        f"dflash2 CPU vs {get_device()} selector mismatch step[{s}] ({label}): cpu={c_sel} vs gpu={g_sel}"
                    )
                print(f"  [PASS] dflash2 CPU vs {get_device()} exact parity ({label}, {multi_steps} steps)")

        # Smoke test CLI `run --draft-model`
        cli_res = subprocess.run(
            [
                str(BIN), "run",
                "--device", get_device(),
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
        print(f"  [cli run + dflash2 gguf ({get_device()})] succeeded (stderr tail: {cli_res.stderr.strip().splitlines()[-1]})")

        # Smoke test HTTP server (`muse-me serve`) with DFlash-2 drafter + --system + --reasoning-effort
        port = 18943
        srv = subprocess.Popen(
            [
                str(BIN), "serve",
                "--device", get_device(),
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
            assert (
                health["status"] == "ok"
                and health["drafter"] is True
                and health["prefix_cache"] is True
            ), f"unexpected /health: {health}"
            print(f"  [GET /health (dflash2)] ok ({health})")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                models_resp = json.loads(r.read().decode())
                assert models_resp["object"] == "list"
                print(f"  [GET /v1/models (dflash2)] ok ({models_resp['data'][0]['id']})")

            # Turn 1: cold prefill (cached_tokens == 0)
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
                assert chat_resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                turn1_reply = chat_resp["choices"][0]["message"]["content"]
                print(f"  [POST /v1/chat/completions turn 1 (dflash2)] ok (usage={chat_resp['usage']})")

            # Turn 2: extends Turn 1 -> must hit KV prefix cache (cached_tokens > 0)
            req_chat2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "Muse-Glimmer-1.5-30B",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": turn1_reply},
                        {"role": "user", "content": "ok"},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_chat2, timeout=10) as r:
                chat_resp2 = json.loads(r.read().decode())
                cached_t2 = chat_resp2["usage"]["prompt_tokens_details"]["cached_tokens"]
                assert cached_t2 > 0, f"expected KV prefix cache hit on turn 2, got {chat_resp2['usage']}"
                print(f"  [POST /v1/chat/completions turn 2 prefix-cache hit (dflash2)] ok (cached_tokens={cached_t2})")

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


