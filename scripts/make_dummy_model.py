#!/usr/bin/env python3
"""
Generate a persistent small synthetic Muse-Glimmer model on disk for manual testing
of `muse-me run`, `muse-me repl`, `muse-me serve`, and `--device cuda`.

Supports exporting:
  - hf       : HuggingFace directory (config.json + model.safetensors F32 + tokenizer.json)
  - bf16     : HuggingFace directory in BF16
  - muse-q8  : Quantized Q8_0 .muse directory (via `muse-me quantize`)
  - muse-q4  : Quantized Q4_0 .muse directory (via `muse-me quantize`)
  - gguf-q8  : Standalone GGUF v3 Q8_0 file (embedded config + tokenizer)
  - gguf-q4  : Standalone GGUF v3 Q4_0 file (embedded config + tokenizer)
  - all      : Export all formats into subdirectories of --out

Also writes a 32x24 RGB `test_image.ppm` for multimodal testing.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from cross_verify import (  # noqa: E402
    BIN,
    build_synthetic_model,
    export_standalone_gguf,
    write_minimal_tokenizer,
)


def write_sample_ppm(path: Path, width: int = 32, height: int = 24, seed: int = 777):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + rgb.tobytes())


def ensure_binary():
    if not BIN.is_file():
        print("Building muse-me (release)...")
        subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)


def export_hf(out_dir: Path, dtype: torch.dtype):
    cfg, model = build_synthetic_model(dtype=dtype)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    write_minimal_tokenizer(
        out_dir,
        cfg.text_config.vocab_size,
        cfg.image_token_id,
        cfg.video_token_id,
    )
    return cfg, model


def main():
    parser = argparse.ArgumentParser(description="Generate a persistent dummy Muse-Glimmer model for testing.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dummy-muse-glimmer"),
        help="Output directory (default: ./dummy-muse-glimmer)",
    )
    parser.add_argument(
        "--format",
        choices=["hf", "bf16", "muse-q8", "muse-q4", "gguf-q8", "gguf-q4", "all"],
        default="hf",
        help="Checkpoint format to generate (default: hf)",
    )
    args = parser.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    ppm_path = out_root / "test_image.ppm"
    write_sample_ppm(ppm_path)

    fmt = args.format
    if fmt == "hf":
        export_hf(out_root, torch.float32)
        target = out_root
    elif fmt == "bf16":
        export_hf(out_root, torch.bfloat16)
        target = out_root
    elif fmt in ("muse-q8", "muse-q4"):
        ensure_binary()
        tmp_hf = out_root / "_tmp_hf"
        export_hf(tmp_hf, torch.float32)
        qtype = "q8_0" if fmt == "muse-q8" else "q4_0"
        subprocess.run(
            [str(BIN), "quantize", "--input", str(tmp_hf), "--output", str(out_root), "--dtype", qtype],
            check=True,
        )
        for f in tmp_hf.iterdir():
            f.unlink()
        tmp_hf.rmdir()
        target = out_root
    elif fmt in ("gguf-q8", "gguf-q4"):
        cfg, model = build_synthetic_model(dtype=torch.float32)
        qtype = "q8_0" if fmt == "gguf-q8" else "q4_0"
        target = out_root / f"muse_dummy_{qtype}.gguf"
        export_standalone_gguf(cfg, model, target, qtype)
    else:  # all
        ensure_binary()
        hf_f32 = out_root / "hf_f32"
        hf_bf16 = out_root / "hf_bf16"
        muse_q8 = out_root / "muse_q8_0"
        muse_q4 = out_root / "muse_q4_0"
        cfg, model = export_hf(hf_f32, torch.float32)
        export_hf(hf_bf16, torch.bfloat16)
        subprocess.run(
            [str(BIN), "quantize", "--input", str(hf_f32), "--output", str(muse_q8), "--dtype", "q8_0"],
            check=True,
        )
        subprocess.run(
            [str(BIN), "quantize", "--input", str(hf_f32), "--output", str(muse_q4), "--dtype", "q4_0"],
            check=True,
        )
        export_standalone_gguf(cfg, model, out_root / "muse_dummy_q8_0.gguf", "q8_0")
        export_standalone_gguf(cfg, model, out_root / "muse_dummy_q4_0.gguf", "q4_0")
        target = hf_f32

    print(f"\nDummy model written to: {target}")
    print(f"Sample test image:      {ppm_path}")
    print("\nTry it with:")
    print(f"  ./target/release/muse-me run   --model {target} --prompt \"hello\" --max-tokens 16")
    print(f"  ./target/release/muse-me run   --model {target} --image {ppm_path} --prompt \"describe\" --max-tokens 16")
    print(f"  ./target/release/muse-me repl  --model {target}")
    print(f"  ./target/release/muse-me serve --model {target} --port 8080")


if __name__ == "__main__":
    main()
