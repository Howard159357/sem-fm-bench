"""scripts/border_occlusion_check.py — causal border-shortcut test (complements scripts/gradcam_check.py), CPU only.

    python scripts/border_occlusion_check.py   # -> results/raw_csv/border_occlusion.csv (+ printed summary)
    OCCLUDE_FILL=reflect BORDER_SET=clip python scripts/border_occlusion_check.py   # CLIP linear-head models

Why: last-block Grad-CAM failed its positive control (the 1-shot sampling-seed-1 model's known edge-stripe false
alarms did not light up the border band: share 0.066 = chance), so it cannot show the ABSENCE of a border shortcut.
Test: replace the 8-px band along all four edges of the (right-cropped) image with the median grey of the interior,
predict again, and compare with the unmodified image:
  defect images  IoU on the INTERIOR only (band excluded, same pixels before/after) -> delta IoU
  clean images   any-pixel false alarm (fpr) and false-alarm area, before/after
A model that relies on the class-correlated dark border rows changes its output when the border is neutralised;
the positive controls (1-shot seed-1 models with edge stripes) must show that effect for the test to be valid.
Images: the same fixed sets as gradcam_check.py.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
sys.path.insert(0, str(REPO / "scripts"))
import eval as ev  # noqa: E402
import gradcam_check as gc  # noqa: E402  (sets TORCH_HOME / HF cache env, shares loaders and image rule)
import preprocess as pp  # noqa: E402
import train  # noqa: E402
from carinthia import CarinthiaSeg, load_index, load_pair  # noqa: E402

BAND = 8
MODELS = gc.MODELS + [
    ("positive control: SAM2 encoder FT 1-shot s1", "sam2_hiera_l_encoder_ft_1_s1_ss1", "last.pt", "A_seed1.json"),
]
CLIP_MODELS = [  # BORDER_SET=clip: are the CLIP linear-head k-shot clean-image false alarms (fpr_clean 0.79-0.91) border-driven?
    ("CLIP linear head (10-shot, s2)", "clip_vitb16_linear_head_10_s2_ss2", "last.pt", "A_seed2.json"),
    ("CLIP linear head (10-shot, s0)", "clip_vitb16_linear_head_10_s0_ss0", "last.pt", "A_seed0.json"),
    ("CLIP linear head (4-shot, s2)", "clip_vitb16_linear_head_4_s2_ss2", "last.pt", "A_seed2.json"),
    ("positive control: ImageNet full FT 1-shot s1", "imagenet_vitb16_full_ft_1_s1_ss1", "last.pt", "A_seed1.json"),
]
BORDER_SET = os.environ.get("BORDER_SET", "main")            # main | clip
if BORDER_SET == "clip":
    MODELS = CLIP_MODELS
OUT_CSV = REPO / "results" / "raw_csv" / (f"border_occlusion_{os.environ.get('OCCLUDE_FILL', 'median')}"
                                          + ("" if BORDER_SET == "main" else f"_{BORDER_SET}") + ".csv")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


@torch.no_grad()
def predict(model, x: torch.Tensor, h: int, w: int) -> np.ndarray:
    return pp.unpad(torch.sigmoid(train.forward_model(model, x[None]).float())[0, 0], h, w).numpy() > 0.5


FILL = os.environ.get("OCCLUDE_FILL", "median")              # median | reflect


def occlude(x: torch.Tensor, h: int, w: int, fill: str = FILL) -> torch.Tensor:
    """Normalised (3, H, W) padded input -> copy whose 8-px band of the VALID h x w area is replaced.
    median: flat interior-median grey (creates an artificial straight edge at the band boundary);
    reflect: the band is the mirror image of the next 8 interior rows/columns (removes the border rows' own
    intensity, e.g. the class-6 dark rows, while keeping local texture and no new edge)."""
    raw = x * STD + MEAN                                         # back to [0, 1]
    y = raw.clone()
    if fill == "median":
        med = raw[0, BAND:h - BAND, BAND:w - BAND].median()
        for sl in ((slice(0, BAND), slice(0, w)), (slice(h - BAND, h), slice(0, w)),
                   (slice(0, h), slice(0, BAND)), (slice(0, h), slice(w - BAND, w))):
            y[:, sl[0], sl[1]] = med
    else:
        y[:, :BAND, :w] = y[:, BAND:2 * BAND, :w].flip(1)
        y[:, h - BAND:h, :w] = y[:, h - 2 * BAND:h - BAND, :w].flip(1)
        y[:, :h, :BAND] = y[:, :h, BAND:2 * BAND].flip(2)
        y[:, :h, w - BAND:w] = y[:, :h, w - 2 * BAND:w - BAND].flip(2)
    return (y - MEAN) / STD


def interior_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred[BAND:-BAND, BAND:-BAND], gt[BAND:-BAND, BAND:-BAND]
    u = (p | g).sum()
    return float((p & g).sum() / u) if u else float("nan")


def main() -> int:
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "6")))
    t0 = time.perf_counter()
    index = load_index()
    rows = []
    for label, run, ckpt, split in MODELS:
        items = gc.pick_items(split, index, label.startswith("positive"))
        model, pm = gc.load(run, ckpt)
        for it in items:
            s = CarinthiaSeg([it], pm)[0]
            v = s["valid"][0]
            h, w = int(v.any(dim=1).sum()), int(v.any(dim=0).sum())
            a = predict(model, s["image"], h, w)
            b = predict(model, occlude(s["image"], h, w), h, w)
            _, gt = load_pair(it)
            r = dict(model=label, run=run, image=it.image_id, cls=it.cls, fp_area_before=int(a.sum()) if it.cls == "6" else "",
                     fp_area_after=int(b.sum()) if it.cls == "6" else "",
                     iou_before=interior_iou(a, gt) if it.cls != "6" else "", iou_after=interior_iou(b, gt) if it.cls != "6" else "")
            rows.append(r)
        print(f"  {label}: {len(items)} images, {time.perf_counter() - t0:.0f} s", flush=True)
        del model
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("\nmodel | defect 1/3/4: interior IoU before -> after (mean delta, max |delta|) | clean: fpr before -> after, "
          "median FP area before -> after")
    for label, *_ in MODELS:
        d = [r for r in rows if r["model"] == label and r["cls"] != "6"]
        c = [r for r in rows if r["model"] == label and r["cls"] == "6"]
        txt = f"{label} |"
        if d:
            bi = np.array([r["iou_before"] for r in d], float); ai = np.array([r["iou_after"] for r in d], float)
            ok = ~(np.isnan(bi) | np.isnan(ai))
            txt += f" IoU {np.mean(bi[ok]):.3f} -> {np.mean(ai[ok]):.3f} (delta {np.mean(ai[ok] - bi[ok]):+.4f}, max |delta| {np.max(np.abs(ai[ok] - bi[ok])):.3f}) |"
        if c:
            fb = np.array([r["fp_area_before"] for r in c], float); fa = np.array([r["fp_area_after"] for r in c], float)
            txt += f" fpr {np.mean(fb > 0):.2f} -> {np.mean(fa > 0):.2f}, FP area {np.median(fb):.0f} -> {np.median(fa):.0f} px"
        print(txt)
    print(f"wrote {OUT_CSV.relative_to(REPO)} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
