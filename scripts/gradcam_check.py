"""scripts/gradcam_check.py — Grad-CAM shortcut check for the ViT arms, CPU only.

    python scripts/gradcam_check.py     # -> results/raw_csv/gradcam_shortcut.csv, results/figures/gradcam_shortcut.png

Question: does a segmentation model's evidence sit on the defect, or on image-border cues that are class-correlated in
Carinthia (right-edge dark columns - cropped at load time; dark top/bottom rows of class 6)?
Method (Grad-CAM for segmentation, Vinogradova et al. 2020): target score = sum of the logits over the predicted
defect pixels (all pixels if the prediction is empty); CAM = ReLU(sum_c mean(dS/dA_c) * A_c) on the patch tokens of
the LAST ViT block (30 x 30 grid at 480 px), upsampled to the image and cropped to the valid 476 x 480 area.
Per image we report the share of positive CAM mass
  border  inside the 8-px band along all four edges   (its area share is the "chance" level, ~6.6%)
  defect  inside the ground-truth mask dilated by 8 px (defect images only; chance = its area share)
A shortcut shows as border share >> border area share. Positive control: the 1-shot sampling-seed-1 model, which
produces edge-stripe false alarms on clean images, should show high border share there.
Images (fixed rule): split A seed 0 test, sorted by id: all class-1, first 20 of class 3, first 20 of class 4, first 20
of class 6 (clean); the positive control uses the first 20 clean test images of split A seed 1.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from semfm_paths import RUNS, WEIGHTS  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import preprocess as pp  # noqa: E402
import train  # noqa: E402
from carinthia import CarinthiaSeg, load_index, load_pair, load_split_items  # noqa: E402

BAND = 8
MODELS = [  # (label, run, checkpoint, split)
    ("ImageNet ViT-B full FT (full, s0)", "imagenet_vitb16_full_ft_full_s0", "best.pt", "A_seed0.json"),
    ("MAE ViT-B full FT (full, s0)", "mae_carinthia_full_ft_full_s0", "best.pt", "A_seed0.json"),
    ("ImageNet ViT-B full FT (10-shot, s0)", "imagenet_vitb16_full_ft_10_s0_ss0", "last.pt", "A_seed0.json"),
    ("MAE ViT-B full FT (10-shot, s0)", "mae_carinthia_full_ft_10_s0_ss0", "last.pt", "A_seed0.json"),
    ("positive control: ImageNet full FT 1-shot s1", "imagenet_vitb16_full_ft_1_s1_ss1", "last.pt", "A_seed1.json"),
]
# Row names printed in the figure: the same model and method names as the tables and the documentation pages. The
# labels above stay as they are because they are the keys of the `model` column in the result CSV.
DISPLAY = {
    "ImageNet ViT-B full FT (full, s0)": "ViT (ImageNet), full fine-tuning\n(all labels, repeat 1)",
    "MAE ViT-B full FT (full, s0)": "MAE (Carinthia), full fine-tuning\n(all labels, repeat 1)",
    "ImageNet ViT-B full FT (10-shot, s0)": "ViT (ImageNet), full fine-tuning\n(10 labelled images per class,\nrepeat 1)",
    "MAE ViT-B full FT (10-shot, s0)": "MAE (Carinthia), full fine-tuning\n(10 labelled images per class,\nrepeat 1)",
    "positive control: ImageNet full FT 1-shot s1": "positive control:\nViT (ImageNet), full fine-tuning\n(1 labelled image per class,\nrepeat 2)",
}
OUT_CSV = REPO / "results" / "raw_csv" / "gradcam_shortcut.csv"
OUT_FIG = REPO / "results" / "figures" / "gradcam_shortcut.png"


def pick_items(split: str, index, control: bool) -> list:
    test = sorted(load_split_items(split, "test", index), key=lambda it: it.image_id)
    if control:
        return [it for it in test if it.cls == "6"][:20]
    by = {c: [it for it in test if it.cls == c] for c in ("1", "3", "4", "6")}
    return by["1"] + by["3"][:20] + by["4"][:20] + by["6"][:20]


def load(run: str, ckpt: str):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(RUNS / run / "config.yaml")
    cfg.pretrained = True
    model = train.build_model(cfg)[0]
    train.load_state(model, RUNS / run / ckpt, torch.device("cpu"))
    return model.eval(), int(cfg.backbone.pad_multiple)


def gradcam(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """-> (cam (H, W) >= 0 at input size, logits (H, W))."""
    vit = model.backbone.vit
    store = {}

    def hook(_m, _inp, out):
        out.retain_grad()
        store["a"] = out

    h = vit.blocks[-1].register_forward_hook(hook)
    try:
        logits = model(x)[0, 0]
    finally:
        h.remove()
    pred = logits > 0
    score = logits[pred].sum() if pred.any() else logits.sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    a, g = store["a"][0], store["a"].grad[0]                       # (prefix + N, C)
    npref = vit.num_prefix_tokens
    a, g = a[npref:], g[npref:]
    H, W = x.shape[-2:]
    gh, gw = H // 16, W // 16
    w = g.mean(0)                                                  # (C,)
    cam = F.relu((a * w).sum(-1)).reshape(1, 1, gh, gw)
    cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().numpy(), logits.detach().numpy()


def shares(cam: np.ndarray, gt: np.ndarray | None) -> dict:
    tot = float(cam.sum()) + 1e-12
    band = np.zeros_like(cam, bool)
    band[:BAND] = band[-BAND:] = band[:, :BAND] = band[:, -BAND:] = True
    out = {"border_share": float(cam[band].sum()) / tot, "border_area": float(band.mean())}
    if gt is not None and gt.any():
        from scipy.ndimage import binary_dilation

        d = binary_dilation(gt, iterations=BAND)
        out.update(defect_share=float(cam[d].sum()) / tot, defect_area=float(d.mean()))
    return out


def main() -> int:
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "6")))
    t0 = time.perf_counter()
    index = load_index()
    rows, examples = [], {}
    for label, run, ckpt, split in MODELS:
        control = label.startswith("positive")
        items = pick_items(split, index, control)
        model, pm = load(run, ckpt)
        for it in items:
            s = CarinthiaSeg([it], pm)[0]
            v = s["valid"][0]
            h, w = int(v.any(dim=1).sum()), int(v.any(dim=0).sum())
            cam, logits = gradcam(model, s["image"][None])
            cam, logits = pp.unpad(cam, h, w), pp.unpad(logits, h, w)
            _, gt = load_pair(it)
            r = dict(model=label, run=run, image=it.image_id, cls=it.cls, pred_area=int((logits > 0).sum()),
                     **shares(cam, gt if it.cls != "6" else None))
            rows.append(r)
            key = (label, it.cls)
            if key not in examples:
                examples[key] = (load_pair(it)[0], cam, logits > 0, gt)
        print(f"  {label}: {len(items)} images in {time.perf_counter() - t0:.0f} s", flush=True)
        del model
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval=""); wr.writeheader(); wr.writerows(rows)
    print("\nmodel | class group | n | border share (chance) | defect share (chance)")
    for label, *_ in MODELS:
        for grp, cls in (("defect 1/3/4", ("1", "3", "4")), ("clean 6", ("6",))):
            rs = [r for r in rows if r["model"] == label and r["cls"] in cls]
            if not rs:
                continue
            b, ba = np.mean([r["border_share"] for r in rs]), np.mean([r["border_area"] for r in rs])
            d = [r["defect_share"] for r in rs if "defect_share" in r and r["defect_share"] != ""]
            da = [r["defect_area"] for r in rs if "defect_area" in r and r["defect_area"] != ""]
            ds = f"{np.mean(d):.3f} ({np.mean(da):.3f})" if d else "-"
            print(f"{label} | {grp} | {len(rs)} | {b:.3f} ({ba:.3f}) | {ds}")
    plot(examples)
    print(f"wrote {OUT_CSV.relative_to(REPO)} and {OUT_FIG.relative_to(REPO)} in {time.perf_counter() - t0:.0f} s")
    return 0


def plot(examples: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.measure import find_contours

    labels = [m[0] for m in MODELS]
    cols = [("1", "class 1"), ("3", "class 3"), ("4", "class 4"), ("6", "class 6 (clean)")]
    fig, axes = plt.subplots(len(labels), len(cols), figsize=(2.3 * len(cols), 2.3 * len(labels) + 0.6), facecolor="#fcfcfb")
    for i, lab in enumerate(labels):
        for j, (c, title) in enumerate(cols):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if (lab, c) not in examples:              # empty cell: no frame, but the row name of column 0 stays
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.patch.set_visible(False)
                continue
            img, cam, pred, gt = examples[(lab, c)]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.imshow(cam / (cam.max() + 1e-12), cmap="magma", alpha=0.5, vmin=0, vmax=1)
            for cnt in find_contours(gt.astype(float), 0.5):
                ax.plot(cnt[:, 1], cnt[:, 0], color="#1baf7a", lw=1.0)
            if i == 0:
                ax.set_title(title, fontsize=9, color="#3b3a36")
        axes[i, 0].set_ylabel(DISPLAY.get(lab, lab), fontsize=7.5, color="#3b3a36")
    fig.suptitle("Grad-CAM on the last ViT block (bright = evidence for the predicted defect; green = ground truth)",
                 fontsize=10, color="#3b3a36")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_FIG, dpi=140, facecolor="#fcfcfb")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
