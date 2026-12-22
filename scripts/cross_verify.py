#!/usr/bin/env python3
"""
Cross-verification CLI comparing `muse-me` (Rust) against official HuggingFace
`transformers.MuseGlimmerForConditionalGeneration` and DFlash-2 PyTorch reference.

Suites are organized under `scripts/verify_suites/`:
  - `common.py`      : synthetic target builder, verify runners, .muse dequantizers
  - `gguf_export.py` : GGUF v3 / mmproj exporters & GGML quantizers (Q8_0, Q4_0, Q4_K)
  - `core_suite.py`  : HF F32/BF16 & .muse Q8_0/Q4_0 text/vision/CLI/server parity
  - `gguf_suite.py`  : standalone GGUF, llama.cpp Muse-Glimmer GGUF, Q4_K, and mmproj parity
  - `dflash_suite.py`: DFlash-2 drafter (HF/MUSE/GGUF), multi-step KV, CPU-vs-CUDA, and server tests
"""

import argparse
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_suites.common import ROOT, set_device  # noqa: E402
from verify_suites.core_suite import run_parity_suite, run_quantized_parity_suite  # noqa: E402
from verify_suites.dflash_suite import run_dflash2_parity_suite  # noqa: E402
from verify_suites.gguf_suite import (  # noqa: E402
    run_gguf_parity_suite,
    run_gguf_q4k_parity_suite,
    run_llamacpp_mmproj_parity_suite,
    run_llamacpp_muse_glimmer_gguf_suite,
)


def main():
    parser = argparse.ArgumentParser(
        description="Cross-verify muse-me against official HuggingFace Transformers."
    )
    parser.add_argument("--device", default="cpu", help="Target device: cpu or cuda:0 (default: cpu)")
    parser.add_argument("--skip-build", action="store_true", help="Skip cargo build --release")
    parser.add_argument("--only-dflash", action="store_true", help="Run only the DFlash-2 drafter parity suite")
    args = parser.parse_args()
    set_device(args.device)

    if not args.skip_build:
        cmd = ["cargo", "build", "--release"]
        if args.device.startswith("cuda"):
            cmd.extend(["--features", "cuda"])
        print(f"Building muse-me ({' '.join(cmd)})...")
        subprocess.run(cmd, cwd=ROOT, check=True)

    if args.only_dflash:
        run_dflash2_parity_suite()
        print(f"\nDFLASH-2 CROSS-VERIFICATION SUITE ON {args.device.upper()} PASSED!")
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
    print(f"\nALL CROSS-VERIFICATION SUITES ON {args.device.upper()} PASSED!")


if __name__ == "__main__":
    main()
