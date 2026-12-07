"""scripts/make_qual_figs.py — qualitative figures on real Carinthia-S test images (CPU only).

    python scripts/make_qual_figs.py            # -> results/figures/qual_data.png, qual_compare_10shot.png,
                                                #    qual_compare_1shot.png, qual_failure_border.png (+ .svg)

Figures
  qual_data            one test image per class 1-6 (class 6 = clean): image, and image + ground-truth outline.
  qual_compare_<k>shot the same 6 images (rows) x columns: image | ground truth | SAM2, zero-shot (no prompt) |
                       ViT (ImageNet) linear head | DINOv2 LoRA | SAM2 encoder fine-tuning | SAM2 LoRA,
                       k-shot runs with split seed 0 / sampling seed 0, LAST checkpoint (= the main-table rule).
                       Each cell shows that image's IoU (class 6: number of false-alarm pixels instead).
  qual_failure_border  1-shot sampling seed 1 (SAM2 encoder fine-tuning and LoRA) on one clean test image: the thin
                       top/bottom border stripe behind fpr_clean = 0.978, with an enlarged strip.

Image selection is a FIXED rule (no hand-picking): for each defect class 1-5, among the split-A seed-0 test images of
that class, take the image whose IoU averaged over the four 10-shot models (from results/raw_csv/per_image) is the
MEDIAN (lower median for an even count; ties broken by image id). For class 6 (clean) take the first test image in
sorted id order. The 1-shot figure uses the same 6 images. The failure figure uses the first clean test image of
split A seed 1 in sorted id order.
Inference runs on the CPU (the GPU belongs to the training queue); IoU is recomputed from the displayed mask and
compared with the per-image CSV (GPU, bf16) — differences are printed, not hidden.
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
from semfm_paths import RUNS, WEIGHTS  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import eval as ev  # noqa: E402
import preprocess as pp  # noqa: E402
import train  # noqa: E402
from carinthia import CarinthiaSeg, load_index, load_pair, load_split_items  # noqa: E402

OUT = REPO / "results" / "figures"
PER = REPO / "results" / "raw_csv" / "per_image"
CLASSES = ("1", "2", "3", "4", "5", "6")
CLEAN = "6"
COLS = [  # (column title, run-name template or None for SAM2 zero-shot)
    ("SAM2, zero-shot\n(no prompt)", None),
    ("ViT (ImageNet)\nlinear head", "imagenet_vitb16_linear_head_{k}_s0_ss0"),
    ("DINOv2\nLoRA", "dinov2_vitb14_lora_{k}_s0_ss0"),
    ("SAM2\nencoder fine-tuning", "sam2_hiera_l_encoder_ft_{k}_s0_ss0"),
    ("SAM2\nLoRA", "sam2_hiera_l_lora_{k}_s0_ss0"),
]
ZERO_SHOT_RUN = "sam2_hiera_l_zero_shot_full_s0"
FAIL_RUNS = (("SAM2, encoder fine-tuning", "sam2_hiera_l_encoder_ft_1_s1_ss1"), ("SAM2, LoRA", "sam2_hiera_l_lora_1_s1_ss1"))
GT_COLOR, PRED_COLOR, INK, MUTED, SURFACE = "#1baf7a", "#eb6834", "#3b3a36", "#6b6a66", "#fcfcfb"


# --------------------------------------------------------------------------- selection
def per_image(run: str) -> dict[str, dict]:
    with open(PER / f"{run}.csv", newline="", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def select_images(index) -> dict[str, object]:
    """class -> Item, by the fixed rule in the module docstring."""
    test = load_split_items("A_seed0.json", "test", index)
    tables = [per_image(t.format(k=10)) for _, t in COLS if t]
    picked = {}
    for c in CLASSES:
        items = sorted((it for it in test if it.cls == c), key=lambda it: it.image_id)
        if not items:
            continue
        if c == CLEAN:
            picked[c] = items[0]
            continue
        score = [(float(np.mean([float(tb[it.image_id]["iou"]) for tb in tables])), it.image_id, it) for it in items]
        score.sort(key=lambda s: (s[0], s[1]))
        picked[c] = score[(len(score) - 1) // 2][2]
    return picked


# --------------------------------------------------------------------------- inference
def load_model(run: str):
    from omegaconf import OmegaConf

    run_dir = RUNS / run
    cfg = OmegaConf.load(run_dir / "config.yaml")
    cfg.pretrained = True
    if str(cfg.backbone.name).startswith("sam2") and str(cfg.backbone.get("prompt", "none")) != "none":
        raise ValueError(f"{run}: prompt {cfg.backbone.prompt!r}, expected 'none' (main setting)")
    model = train.build_model(cfg)[0]
    if (run_dir / "last.pt").is_file():
        train.load_state(model, run_dir / "last.pt", torch.device("cpu"))
    return model.eval(), int(cfg.backbone.pad_multiple)


@torch.no_grad()
def predict(model, pad_multiple: int, item) -> np.ndarray:
    s = CarinthiaSeg([item], pad_multiple)[0]
    v = s["valid"][0]
    h, w = int(v.any(dim=1).sum()), int(v.any(dim=0).sum())
    p = torch.sigmoid(train.forward_model(model, s["image"][None]).float())[0, 0]
    return pp.unpad(p, h, w).numpy() > 0.5


def run_predictions(runs: list[str], items: list) -> dict[tuple[str, str], np.ndarray]:
    out = {}
    for run in runs:
        t = time.perf_counter()
        model, pm = load_model(run)
        for it in items:
            out[(run, it.image_id)] = predict(model, pm, it)
        del model
        print(f"  {run}: {len(items)} images in {time.perf_counter() - t:.1f} s", flush=True)
    return out


# --------------------------------------------------------------------------- drawing
def _show(ax, img, mask_fill=None, outline=None, fill_color=PRED_COLOR):
    from skimage.measure import find_contours

    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    if mask_fill is not None and mask_fill.any():
        rgba = np.zeros((*mask_fill.shape, 4))
        rgba[mask_fill] = (*[int(fill_color[i:i + 2], 16) / 255 for i in (1, 3, 5)], 0.55)
        ax.imshow(rgba, interpolation="nearest")
    if outline is not None and outline.any():
        for cnt in find_contours(outline.astype(float), 0.5):
            ax.plot(cnt[:, 1], cnt[:, 0], color=GT_COLOR, lw=1.1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c3c2b7")


def _cell_label(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE)
    fig.savefig(p.with_suffix(".svg"), facecolor=SURFACE)
    return p


def fig_data(picked: dict, pairs: dict) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(picked), figsize=(2.3 * len(picked), 5.0), facecolor=SURFACE)
    for j, (c, it) in enumerate(picked.items()):
        img, gt = pairs[it.image_id]
        _show(axes[0, j], img)
        _show(axes[1, j], img, outline=gt)
        axes[0, j].set_title(f"class {c}" + (" (clean)" if c == CLEAN else ""), fontsize=10, color=INK)
        frac = gt.mean() * 100
        _cell_label(axes[1, j], "no defect" if c == CLEAN else f"defect {frac:.1f}% of image")
    axes[0, 0].set_ylabel("SEM image", fontsize=9, color=INK)
    axes[1, 0].set_ylabel("+ ground truth\n(green outline)", fontsize=9, color=INK)
    fig.suptitle("Carinthia-S test images, one per class (selection rule: median-IoU image per class; class 6 = clean)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = _save(fig, "qual_data"); plt.close(fig)
    return p


def fig_compare(picked: dict, pairs: dict, preds: dict, k: int, csv_check: list) -> Path:
    import matplotlib.pyplot as plt

    ncol = 2 + len(COLS)
    fig, axes = plt.subplots(len(picked), ncol, figsize=(2.05 * ncol, 2.15 * len(picked) + 0.7), facecolor=SURFACE)
    for i, (c, it) in enumerate(picked.items()):
        img, gt = pairs[it.image_id]
        _show(axes[i, 0], img)
        _show(axes[i, 1], img, mask_fill=gt, fill_color=GT_COLOR)
        axes[i, 0].set_ylabel(f"class {c}" + ("\n(clean)" if c == CLEAN else ""), fontsize=10, color=INK)
        for j, (title, tmpl) in enumerate(COLS):
            run = ZERO_SHOT_RUN if tmpl is None else tmpl.format(k=k)
            pred = preds[(run, it.image_id)]
            ax = axes[i, 2 + j]
            _show(ax, img, mask_fill=pred, outline=gt)
            if c == CLEAN:
                n = int(pred.sum())
                _cell_label(ax, "no false alarm" if n == 0 else f"false alarm {n:,} px")
            else:
                iou = ev.segmentation_metrics(pred, gt, tol=2.0)["iou"]
                _cell_label(ax, f"IoU {iou:.2f}")
                ref = float(per_image(run)[it.image_id]["iou"])
                csv_check.append((run, it.image_id, iou, ref))
        if i == 0:
            for j, t in enumerate(["SEM image", "ground truth"] + [t for t, _ in COLS]):
                axes[0, j].set_title(t, fontsize=9, color=INK)
    fig.suptitle(f"{k} labelled image{'s' if k > 1 else ''} per class (repeat 1, last checkpoint). Orange = model prediction, green outline = ground truth.",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = _save(fig, f"qual_compare_{k}shot"); plt.close(fig)
    return p


def fig_failure(item, img, preds: dict) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1 + len(FAIL_RUNS), figsize=(2.6 * (1 + len(FAIL_RUNS)), 5.4), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=(3, 1.2)))
    h = img.shape[0]
    strip, cols = slice(h - 12, h), slice(0, 48)      # enlarged bottom-left corner, 12 x 48 px
    _show(axes[0, 0], img); axes[0, 0].set_title("clean SEM image\n(no defect)", fontsize=9, color=INK)
    _show(axes[1, 0], img[strip, cols]); axes[1, 0].set_ylabel("bottom-left corner\n12 x 48 px, enlarged", fontsize=8, color=INK)
    for j, (title, run) in enumerate(FAIL_RUNS):
        pred = preds[(run, item.image_id)]
        b = 8
        border = np.zeros_like(pred); border[:b] = border[-b:] = border[:, :b] = border[:, -b:] = True
        _show(axes[0, 1 + j], img, mask_fill=pred)
        axes[0, 1 + j].set_title(f"{title}\n1 image per class, repeat 2", fontsize=9, color=INK)
        _cell_label(axes[0, 1 + j], f"false alarm {int(pred.sum()):,} px ({pred.mean() * 100:.1f}%)\n"
                                    f"{pred[border].sum() / max(int(pred.sum()), 1) * 100:.0f}% within 8 px of the edge")
        _show(axes[1, 1 + j], img[strip, cols], mask_fill=pred[strip, cols])
    fig.suptitle("Failure case: thin stripe along the top/bottom edge on defect-free images (false-alarm rate 0.978)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = _save(fig, "qual_failure_border"); plt.close(fig)
    return p


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "8")))
    t0 = time.perf_counter()
    index = load_index()
    picked = select_images(index)
    print("selected:", {c: it.image_id[:8] for c, it in picked.items()})
    pairs = {it.image_id: load_pair(it) for it in picked.values()}
    items = list(picked.values())
    runs = [ZERO_SHOT_RUN] + [t.format(k=k) for k in (10, 1) for _, t in COLS if t]
    preds = run_predictions(runs, items)
    check: list = []
    paths = [fig_data(picked, pairs), fig_compare(picked, pairs, preds, 10, check), fig_compare(picked, pairs, preds, 1, check)]
    clean1 = sorted((it for it in load_split_items("A_seed1.json", "test", index) if it.cls == CLEAN), key=lambda it: it.image_id)[0]
    fpreds = run_predictions([r for _, r in FAIL_RUNS], [clean1])
    paths.append(fig_failure(clean1, load_pair(clean1)[0], fpreds))
    d = [abs(a - b) for _, _, a, b in check]
    print(f"IoU recomputed on CPU vs per-image CSV (GPU bf16): max |diff| {max(d):.4f}, mean {np.mean(d):.4f} over {len(d)} cells")
    for run, iid, a, b in check:
        if abs(a - b) > 0.02:
            print(f"  note: {run} {iid[:8]} CPU {a:.3f} vs CSV {b:.3f}")
    for p in paths:
        print("wrote", p.relative_to(REPO), "(+ .svg)")
    print(f"total {time.perf_counter() - t0:.0f} s on CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
