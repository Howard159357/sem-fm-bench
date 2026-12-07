"""scripts/verify_dinov2.py — gate for the DINOv2 ViT-B/14 weights: the timm re-packaged
weights are used ONLY if their patch features match Meta's torch.hub model on a real Carinthia image.

    python scripts/verify_dinov2.py [--image <path>] [--tol 1e-4]

Reports sha256 + sizes of both files, parameter counts, max/mean |timm - official| over the L2-normalised patch tokens
(476x480 crop padded to 476x490 for p=14, fp32, same input tensor), GPU timing, and exits 1 if max diff >= tol.
Official model: torch.hub facebookresearch/dinov2 @ backbones.dinov2.DINOV2_COMMIT, dinov2_vitb14 (TORCH_HOME cache).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from backbones.dinov2 import DINOV2_COMMIT  # noqa: E402
from backbones.vit import build_features  # noqa: E402
from semfm_paths import CARINTHIA, WEIGHTS  # noqa: E402
import carinthia as ca  # noqa: E402
import preprocess as pp  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_carinthia_image() -> Path:
    with open(CARINTHIA / "data" / "carinthia.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f, delimiter=";"))
    return CARINTHIA / row["image_path"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # input: real Carinthia image, cropped 476x480, padded (reflect) to 476x490 -> ImageNet-normalised tensor
    raw = pp.load_image(a.image or first_carinthia_image())
    padded, h, w = pp.pad_to_multiple(raw, 14)
    x = torch.from_numpy(ca.to_tensor_image(padded))[None].to(dev)
    print(f"input {tuple(x.shape)} from {a.image or first_carinthia_image()} (valid {h}x{w})")

    # timm
    enc = build_features("dinov2_vitb14", pretrained=True).to(dev).eval()
    cfg = enc.vit.pretrained_cfg
    from huggingface_hub import hf_hub_download
    p_timm = Path(hf_hub_download(cfg["hf_hub_id"], cfg.get("hf_hub_filename") or "model.safetensors"))
    print(f"timm {cfg['hf_hub_id']}: {p_timm} | {p_timm.stat().st_size:,} bytes | sha256 {sha256(p_timm)} | params {sum(p.numel() for p in enc.parameters()):,}")

    # official
    off = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_COMMIT}", "dinov2_vitb14", pretrained=True, skip_validation=True).to(dev).eval()
    p_off = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / "dinov2_vitb14_pretrain.pth"
    print(f"official dinov2_vitb14 @ {DINOV2_COMMIT}: {p_off} | {p_off.stat().st_size:,} bytes | sha256 {sha256(p_off)} | params {sum(p.numel() for p in off.parameters()):,}")

    with torch.no_grad():
        f_timm = enc(x)                                              # (1, 768, 34, 35), final-normed patch tokens
        t_timm = f_timm.flatten(2).transpose(1, 2)                   # (1, N, 768)
        t_off = off.forward_features(x)["x_norm_patchtokens"]        # (1, N, 768)
    print(f"tokens timm {tuple(t_timm.shape)} official {tuple(t_off.shape)}")
    d = (t_timm - t_off).abs()
    cos = torch.nn.functional.cosine_similarity(t_timm, t_off, dim=-1)
    print(f"max |timm - official| {d.max().item():.3e} | mean {d.mean().item():.3e} | min cosine {cos.min().item():.6f} | token norm ~{t_off.norm(dim=-1).mean().item():.2f}")

    if dev.type == "cuda":
        for name, m in (("timm", enc), ("official", lambda z: off.forward_features(z)["x_norm_patchtokens"])):
            with torch.no_grad():
                for _ in range(3):
                    m(x)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(20):
                    m(x)
                torch.cuda.synchronize()
            print(f"{name} fp32 forward 476x490: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms")
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

    ok = d.max().item() < a.tol
    print(f"RESULT: {'PASS' if ok else 'FAIL'} (max diff {'<' if ok else '>='} {a.tol:g}) -> use {'timm' if ok else 'OFFICIAL torch.hub'} weights")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
