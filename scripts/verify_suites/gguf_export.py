"""GGUF v3 exporters and GGML block quantizers (Q8_0, Q4_0, Q4_K) for cross-verification."""

import struct
from pathlib import Path

import numpy as np
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration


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


