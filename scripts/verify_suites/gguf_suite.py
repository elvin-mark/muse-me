"""Standalone GGUF, llama.cpp Muse-Glimmer GGUF, Q4_K, and mmproj parity suites."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

from .common import BIN, build_synthetic_model, check_close, run_verify
from .gguf_export import (
    export_llamacpp_mmproj_gguf,
    export_llamacpp_muse_glimmer_gguf,
    export_standalone_gguf,
)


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


