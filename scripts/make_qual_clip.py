"""scripts/make_qual_clip.py — qualitative figures for the CLIP linear-head arm on real Carinthia-S test images (CPU only).

    python scripts/make_qual_clip.py     # -> results/figures/qual_compare_linear_10shot.png, qual_failure_clip.png (+ .svg)

Figures
  qual_compare_linear_10shot  the same 6 test images as qual_compare_10shot (fixed rule of make_qual_figs.select_images)
                              x columns: image | ground truth | ViT (ImageNet) | DINOv2 | CLIP, all
                              linear head, 10-shot, split seed 0 / sampling seed 0, LAST checkpoint (main-table rule).
  qual_failure_clip           where CLIP's clean-image false alarms are: one clean test image of split A seed 0, chosen by
                              a FIXED rule = among the clean test images on which the CLIP 10-shot s0 model raises a
                              false alarm (per-image CSV), the one with the MEDIAN false-alarm area (lower median, ties by
                              image id). Panels: CLIP / DINOv2 / ImageNet predictions with every false-alarm blob boxed,
                              plus an enlarged crop around CLIP's largest blob.
Inference on the CPU; IoU and false-alarm area are recomputed from the displayed masks and compared with the CSV.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_qual_figs as q  # noqa: E402  (sets TORCH_HOME / HF cache, offline)

from carinthia import load_index, load_pair, load_split_items  # noqa: E402

COLS = [("ViT (ImageNet)\nlinear head", "imagenet_vitb16_linear_head_{k}_s0_ss0"),
        ("DINOv2\nlinear head", "dinov2_vitb14_linear_head_{k}_s0_ss0"),
        ("CLIP\nlinear head", "clip_vitb16_linear_head_{k}_s0_ss0")]
K = 10
BOX = "#d03b3b"


def pick_clean(index):
    """Clean test image (split A seed 0) with the median CLIP false-alarm area among those that have one."""
    tb = q.per_image(COLS[2][1].format(k=K))
    clean = [it for it in load_split_items("A_seed0.json", "test", index) if it.cls == q.CLEAN]
    s = sorted(((int(tb[it.image_id]["pred_area"]), it.image_id, it) for it in clean if int(tb[it.image_id]["pred_area"]) > 0),
               key=lambda t: (t[0], t[1]))
    return s[(len(s) - 1) // 2][2], len(s), len(clean)


def fig_compare(picked, pairs, preds, check) -> Path:
    import matplotlib.pyplot as plt

    ncol = 2 + len(COLS)
    fig, axes = plt.subplots(len(picked), ncol, figsize=(2.15 * ncol, 2.15 * len(picked) + 0.7), facecolor=q.SURFACE)
    for i, (c, it) in enumerate(picked.items()):
        img, gt = pairs[it.image_id]
        q._show(axes[i, 0], img)
        q._show(axes[i, 1], img, mask_fill=gt, fill_color=q.GT_COLOR)
        axes[i, 0].set_ylabel(f"class {c}" + ("\n(clean)" if c == q.CLEAN else ""), fontsize=10, color=q.INK)
        for j, (title, tmpl) in enumerate(COLS):
            run = tmpl.format(k=K)
            pred = preds[(run, it.image_id)]
            q._show(axes[i, 2 + j], img, mask_fill=pred, outline=gt)
            if c == q.CLEAN:
                n = int(pred.sum())
                q._cell_label(axes[i, 2 + j], "no false alarm" if n == 0 else f"false alarm {n:,} px")
                check.append((run, it.image_id, "area", n, int(q.per_image(run)[it.image_id]["pred_area"])))
            else:
                iou = q.ev.segmentation_metrics(pred, gt, tol=2.0)["iou"]
                q._cell_label(axes[i, 2 + j], f"IoU {iou:.2f}")
                check.append((run, it.image_id, "iou", iou, float(q.per_image(run)[it.image_id]["iou"])))
        if i == 0:
            for j, t in enumerate(["SEM image", "ground truth"] + [t for t, _ in COLS]):
                axes[0, j].set_title(t, fontsize=9, color=q.INK)
    fig.suptitle(f"Linear head, {K} labelled images per class (repeat 1, last checkpoint). Orange = prediction, green outline = ground truth.",
                 fontsize=10, color=q.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = q._save(fig, f"qual_compare_linear_{K}shot"); plt.close(fig)
    return p


def fig_failure(item, img, preds, n_fa: int, n_clean: int) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from skimage.measure import label, regionprops

    order = [COLS[2], COLS[1], COLS[0]]                      # CLIP first
    fig, axes = plt.subplots(1, 2 + len(order), figsize=(2.9 * (2 + len(order)), 3.6), facecolor=q.SURFACE)
    q._show(axes[0], img); axes[0].set_title("clean SEM image\n(no defect)", fontsize=9, color=q.INK)
    clip_pred = preds[(COLS[2][1].format(k=K), item.image_id)]
    regs = sorted(regionprops(label(clip_pred)), key=lambda r: -r.area)
    for j, (title, tmpl) in enumerate(order):
        pred = preds[(tmpl.format(k=K), item.image_id)]
        ax = axes[1 + j]
        q._show(ax, img, mask_fill=pred)
        rr = regionprops(label(pred))
        for r in rr:
            y0, x0, y1, x1 = r.bbox
            ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, fill=False, ec=BOX, lw=1.2))
        ax.set_title(f"{title.replace(chr(10), ', ')}\n{K} labelled images per class, repeat 1", fontsize=9, color=q.INK)
        n = int(pred.sum())
        q._cell_label(ax, "no false alarm" if n == 0 else f"false alarm {n:,} px ({pred.mean() * 100:.2f}%)\n{len(rr)} blob(s), boxed")
    ax = axes[-1]
    if regs:
        cy, cx = (int(v) for v in regs[0].centroid)
        h, w = img.shape
        half = 40
        ys, xs = slice(max(0, cy - half), min(h, cy + half)), slice(max(0, cx - half), min(w, cx + half))
        q._show(ax, img[ys, xs], mask_fill=clip_pred[ys, xs])
        ax.set_title(f"CLIP, largest blob enlarged\n{2 * half} x {2 * half} px around ({cx}, {cy})", fontsize=9, color=q.INK)
        axes[1].add_patch(Rectangle((xs.start, ys.start), xs.stop - xs.start, ys.stop - ys.start, fill=False, ec=q.INK, lw=1.0, ls="--"))
    fig.suptitle(f"Where CLIP's false alarms on defect-free images are (CLIP, linear head, {K} labelled images per class, "
                 f"repeat 1, flags {n_fa} of {n_clean} defect-free test images; "
                 f"this one has the median area). Red boxes = false-alarm blobs.", fontsize=9.5, color=q.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = q._save(fig, "qual_failure_clip"); plt.close(fig)
    return p


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "8")))
    t0 = time.perf_counter()
    index = load_index()
    picked = q.select_images(index)
    clean, n_fa, n_clean = pick_clean(index)
    print("selected:", {c: it.image_id[:8] for c, it in picked.items()}, "| failure image", clean.image_id[:8])
    items = list(picked.values()) + [clean]
    pairs = {it.image_id: load_pair(it) for it in items}
    preds = q.run_predictions([t.format(k=K) for _, t in COLS], items)
    check: list = []
    paths = [fig_compare(picked, pairs, preds, check), fig_failure(clean, pairs[clean.image_id][0], preds, n_fa, n_clean)]
    for run, iid, kind, a, b in check:
        bad = abs(a - b) > (0.02 if kind == "iou" else max(20, 0.1 * b))
        if bad:
            print(f"  note: {run} {iid[:8]} {kind} CPU {a} vs CSV {b}")
    di = [abs(a - b) for _, _, k, a, b in check if k == "iou"]
    print(f"IoU CPU vs CSV: max |diff| {max(di):.4f} over {len(di)} cells")
    for p in paths:
        print("wrote", p.relative_to(q.REPO), "(+ .svg)")
    print(f"total {time.perf_counter() - t0:.0f} s on CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
