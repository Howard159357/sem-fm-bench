"""scripts/verify_dinov3.py — check the local DINOv3 ViT-B/16 weights: sha256, both loaders agree, GPU timing.

    python scripts/verify_dinov3.py [--image <path>] [--size 480]
Reports: snapshot path + sizes + sha256, parameter counts, output shapes, max/mean |HF - official| on the
normalized patch tokens of one real Carinthia image (cropped 476x480 -> resized to --size), and the GPU forward time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from backbones import dinov3 as d3  # noqa: E402
from semfm_paths import CARINTHIA  # noqa: E402
import preprocess as pp  # noqa: E402


def first_carinthia_image() -> Path:
    with open(CARINTHIA / "data" / "carinthia.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f, delimiter=";"))
    return CARINTHIA / row["image_path"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--size", type=int, default=480)
    a = ap.parse_args(argv)

    d = d3.HF_DIR
    print("snapshot:", d)
    for f in sorted(d.iterdir()):
        if f.is_file():
            sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.suffix == ".safetensors" else ""
            print(f"  {f.name:28s} {f.stat().st_size:>12,d} bytes {sha}")

    img_path = a.image or first_carinthia_image()
    raw = pp.load_image(img_path)                       # cropped 476x480 (H, W)
    x = d3.preprocess(raw, a.size)
    print(f"image: {img_path.name}  cropped {raw.shape} -> input {tuple(x.shape)}")

    hf = d3.build_hf("cpu")
    off = d3.build_official("cpu")
    print("params: hf", sum(p.numel() for p in hf.parameters()), "| official", sum(p.numel() for p in off.parameters()))
    t_hf, t_off = d3.patch_tokens_hf(hf, x), d3.patch_tokens_official(off, x)
    print("patch tokens: hf", tuple(t_hf.shape), "| official", tuple(t_off.shape))
    diff = (t_hf - t_off).abs()
    print(f"CPU fp32 |hf - official|: max {diff.max().item():.3e}  mean {diff.mean().item():.3e}  "
          f"(token norm mean {t_off.norm(dim=-1).mean().item():.2f})")

    if torch.cuda.is_available():
        dev = "cuda"
        hf_g = hf.to(dev)
        xg = x.to(dev)
        for _ in range(3):
            d3.patch_tokens_hf(hf_g, xg)
        torch.cuda.synchronize()
        n = 10
        t0 = time.perf_counter()
        for _ in range(n):
            d3.patch_tokens_hf(hf_g, xg)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / n * 1000
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                d3.patch_tokens_hf(hf_g, xg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                d3.patch_tokens_hf(hf_g, xg)
            torch.cuda.synchronize()
        ms_bf16 = (time.perf_counter() - t0) / n * 1000
        print(f"GPU {torch.cuda.get_device_name(0)}: forward 1x3x{a.size}x{a.size}  fp32 {ms:.1f} ms  bf16 {ms_bf16:.1f} ms  "
              f"peak mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        t_g = d3.patch_tokens_hf(hf_g, xg).float().cpu()
        print(f"GPU fp32 vs CPU fp32 |diff| max {(t_g - t_hf).abs().max().item():.3e}")
    else:
        print("CUDA not available: skipped GPU timing")
    ok = diff.max().item() < 1e-4
    print("VERDICT:", "OK (loaders agree < 1e-4)" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
