"""baselines/sauvola.py — classical baseline: Sauvola local threshold + morphology.

No learning. The only free parameters (window size, k, polarity, min object area) are chosen on the split's
VAL set by macro Dice over the main classes, then applied once to TEST; one CSV row per split seed.

    python baselines/sauvola.py --seeds 0 1 2 --out results/raw_csv/segmentation.csv
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from skimage.filters import threshold_sauvola
from scipy import ndimage as ndi
from skimage.morphology import disk

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
import eval as ev  # noqa: E402
import preprocess as pp  # noqa: E402
from carinthia import load_index, load_split_items  # noqa: E402

GRID = {"window": (11, 15, 31, 63, 127), "k": (0.2, 0.35, 0.5, 0.7), "polarity": ("bright", "dark"), "min_area": (16, 64, 256, 1024)}
# v1 grid (window <= 63, min_area >= 64) selected window=63 / min_area=64 on all seeds (edge); v2 widens one step each.


def sauvola_mask(img_u8: np.ndarray, window: int, k: float, polarity: str, min_area: int) -> np.ndarray:
    thr = threshold_sauvola(img_u8, window_size=window, k=k)  # uint8 in: R = 127.5 (float input would set R = 1 and break the scale)
    m = img_u8 > thr if polarity == "bright" else img_u8 < thr
    m = ndi.binary_opening(m, structure=disk(1))
    m = ndi.binary_closing(m, structure=disk(2))
    return remove_small_components(m, min_area)


def remove_small_components(m: np.ndarray, min_area: int) -> np.ndarray:
    """Drop 8-connected components with fewer than `min_area` pixels (API-stable replacement for skimage's)."""
    lab, n = ndi.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]


def evaluate(items, params: dict, tol: float = 2.0) -> list[dict]:
    recs = []
    for it in items:
        img, gt = pp.load_image(it.image_path), pp.load_mask(it.mask_path)
        m = ev.segmentation_metrics(sauvola_mask(img, **params), gt, tol=tol)
        m["cls"], m["image"] = it.cls, it.image_id
        recs.append(m)
    return recs


def select_on_val(val_items, grid=GRID, subsample: int = 4) -> tuple[dict, float]:
    """Grid search on (a stride-subsampled) val set; score = macro Dice over MAIN_MACRO_CLASSES."""
    sub = val_items[::subsample] if subsample > 1 else val_items
    best, best_score = None, -1.0
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        agg = ev.aggregate_by_class(evaluate(sub, params), macro_classes=ev.MAIN_MACRO_CLASSES, clean_classes=ev.CLEAN_CLASSES)
        score = agg["macro"]["dice"]
        if score > best_score:
            best, best_score = params, score
    return best, best_score


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=REPO / "results/raw_csv/segmentation.csv")
    ap.add_argument("--per-image-dir", type=Path, default=REPO / "results/raw_csv/per_image")
    ap.add_argument("--tol", type=float, default=2.0)
    a = ap.parse_args(argv)
    index = load_index()
    for seed in a.seeds:
        val = load_split_items(f"A_seed{seed}.json", "val", index)
        test = load_split_items(f"A_seed{seed}.json", "test", index)
        t0 = time.perf_counter()
        params, val_score = select_on_val(val)
        sel_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        recs = evaluate(test, params, a.tol)
        ms_per_img = (time.perf_counter() - t0) / len(test) * 1000
        agg = ev.aggregate_by_class(recs, macro_classes=ev.MAIN_MACRO_CLASSES, clean_classes=ev.CLEAN_CLASSES)
        tags = {"run_id": f"sauvola_A{seed}", "seed": seed, "backbone": "sauvola", "adapt": "none", "shot": "full", "select_rule": "val_best",
                "bf1_tol_px": a.tol, "params": ";".join(f"{k}={v}" for k, v in params.items()),
                "val_dice_macro": round(val_score, 4), "train_gpu_hours": 0.0, "select_cpu_s": round(sel_s, 1),
                "infer_ms_per_img": round(ms_per_img, 2), "trainable_params": 0}
        row = ev.write_run_row(a.out, tags, agg)
        a.per_image_dir.mkdir(parents=True, exist_ok=True)
        import csv
        with open(a.per_image_dir / f"sauvola_A{seed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
        print(f"seed {seed}: params {params} (val macro Dice {val_score:.4f}) -> test IoU macro {row['iou_macro']:.4f} "
              f"Dice {row['dice_macro']:.4f} BF1 {row['bf1_macro']:.4f} ASSD {row['assd_macro']:.2f} fpr_clean {row['fpr_clean']:.3f} "
              f"| {ms_per_img:.1f} ms/img")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
