"""scripts/fetch_weights.py — download the ViT backbone weights into ../../weights (never into the repo).

    python scripts/fetch_weights.py            # all three
    python scripts/fetch_weights.py --only timm # or --only official

1. timm  vit_base_patch16_224.augreg_in21k_ft_in1k  (ImageNet ViT-B/16)      -> $HF_HUB_CACHE (weights/hf_cache)
2. timm  vit_base_patch14_dinov2.lvd142m           (DINOv2 ViT-B/14, timm)  -> $HF_HUB_CACHE
3. torch.hub facebookresearch/dinov2 @ DINOV2_COMMIT, dinov2_vitb14 (official .pth) -> $TORCH_HOME/hub
Prints file paths, sizes and sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from backbones.dinov2 import DINOV2_COMMIT  # noqa: E402
from semfm_paths import WEIGHTS  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

TIMM_MODELS = ("vit_base_patch16_224.augreg_in21k_ft_in1k", "vit_base_patch14_dinov2.lvd142m")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_timm() -> None:
    import timm
    from huggingface_hub import hf_hub_download

    for name in TIMM_MODELS:
        m = timm.create_model(name, pretrained=True, num_classes=0)
        cfg = m.pretrained_cfg
        repo = cfg.get("hf_hub_id")
        p = Path(hf_hub_download(repo, cfg.get("hf_hub_filename") or "model.safetensors"))
        print(f"timm {name}: {repo} -> {p} | {p.stat().st_size:,} bytes | sha256 {sha256(p)}")


def fetch_official() -> None:
    import torch

    m = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_COMMIT}", "dinov2_vitb14", pretrained=True, skip_validation=True)
    ck = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / "dinov2_vitb14_pretrain.pth"
    n = sum(p.numel() for p in m.parameters())
    print(f"official dinov2_vitb14 @ {DINOV2_COMMIT}: {ck} | {ck.stat().st_size:,} bytes | sha256 {sha256(ck)} | params {n:,}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["timm", "official"], default=None)
    a = ap.parse_args(argv)
    if a.only in (None, "timm"):
        fetch_timm()
    if a.only in (None, "official"):
        fetch_official()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
