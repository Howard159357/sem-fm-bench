"""noise_eval.py — trained segmentation models on the degraded split-C test images (Dice vs measured SNR).

    python noise_eval.py --seed 0 --device cuda                 # every arm of FULL_ARMS for split seed 0
    python noise_eval.py --seed 0 --device cpu --smoke          # 3 images x 2 cells x 2 arms, nothing written to the repo

For split seed s, all models of FULL_ARMS (main setting, full shot, val-best checkpoint = the main-table rule) are loaded
together; every (image, cell) is degraded ONCE (degrade/nist_grid.py, noise seeded per image and cell) and fed to every
model, so all arms see identical pixels. Every protocol choice is a flag or a constant here.
Outputs
  $RUNS/noise/seed{s}_per_image.csv    one row per (arm, image, cell): iou, dice, pred_area, snr4, snr9, ... (resumable)
  results/raw_csv/noise_grid.csv       one row per (arm, seed, cell): dice / iou macro (classes 1/3/4), micro, fpr_clean,
                                       median snr4 / snr9 over the defect images, lambda_mean, snr_version
Only Dice and IoU are computed (BF1 / ASSD would cost hours of CPU for 1.4 M predictions; Dice is the axis of the noise test).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from semfm_paths import RUNS, WEIGHTS  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import eval as ev  # noqa: E402
from degrade import nist_grid as ng  # noqa: E402

FULL_ARMS = [  # (backbone, adapt) main settings with full-shot checkpoints
    ("imagenet_vitb16", "linear_head"), ("imagenet_vitb16", "lora"), ("imagenet_vitb16", "full_ft"),
    ("dinov2_vitb14", "linear_head"), ("dinov2_vitb14", "lora"),
    ("dinov3_vitb16", "linear_head"), ("dinov3_vitb16", "lora"),
    ("clip_vitb16", "linear_head"), ("mae_carinthia", "full_ft"),
    ("sam2_hiera_l", "encoder_ft"), ("sam2_hiera_l", "lora"), ("resnet50", "full_ft"),
]
NOISE_DIR = RUNS / "noise"
OUT_CSV = REPO / "results" / "raw_csv" / "noise_grid.csv"
PER_COLS = ["arm", "image", "cls", "lam", "contrast", "lambda_mean", "snr4", "snr9", "iou", "dice", "pred_area"]
GRID_COLS = ["run_id", "seed", "backbone", "adapt", "shot", "lam", "contrast", "n_images", "lambda_mean", "snr4_median",
             "snr9_median", "dice_macro", "iou_macro", "dice_micro", "fpr_clean", "snr_version"]


def run_dir(bb: str, adapt: str, seed: int) -> Path:
    return RUNS / f"{bb}_{adapt}_full_s{seed}"


def load_arm(bb: str, adapt: str, seed: int, device):
    import torch
    from omegaconf import OmegaConf

    import train

    d = run_dir(bb, adapt, seed)
    cfg = OmegaConf.load(d / "config.yaml")
    if isinstance(cfg.backbone, str):           # the ResNet-50 full_ft runs saved a flat config
        if (cfg.backbone, cfg.adapt) != ("resnet50", "full_ft"):
            raise ValueError(f"{d.name}: unexpected legacy config")
        from adapt.full_ft import build_segmentor

        model = build_segmentor("resnet50", pretrained=False)
        train.load_state(model, d / "best.pt", torch.device("cpu"))
        return model.eval().to(device), int(cfg.pad_multiple)
    cfg.pretrained = True
    if train.variant_of(cfg):
        raise ValueError(f"{d.name}: variant {train.variant_of(cfg)!r}, expected the main setting")
    model = train.build_model(cfg)[0]
    train.load_state(model, d / "best.pt", torch.device("cpu"))
    return model.eval().to(device), int(cfg.backbone.pad_multiple)


def to_input(img_u8: np.ndarray, pm: int):
    """Exactly the test-time input of data/carinthia.CarinthiaSeg: uint8 reflect-padded to a SQUARE multiple of pm,
    then ImageNet-normalised 3-channel float. -> (tensor, valid h, valid w)."""
    import torch

    from carinthia import to_tensor_image

    h, w = img_u8.shape
    t = -(-max(h, w) // pm) * pm
    a = np.pad(img_u8, [(0, t - h), (0, t - w)], mode="reflect") if (t - h or t - w) else img_u8
    return torch.from_numpy(to_tensor_image(np.ascontiguousarray(a))), h, w


def predict_batch(model, pm: int, imgs: list[np.ndarray], device) -> list[np.ndarray]:
    import torch

    import train

    xs, hw = zip(*[(t, (h, w)) for t, h, w in (to_input(a, pm) for a in imgs)])
    x = torch.stack(xs).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        p = torch.sigmoid(train.forward_model(model, x).float()).cpu().numpy()[:, 0]
    return [p[i, :h, :w] > 0.5 for i, (h, w) in enumerate(hw)]


def done_cells(per_csv: Path) -> set[tuple[str, str]]:
    if not per_csv.is_file():
        return set()
    with open(per_csv, newline="", encoding="utf-8") as f:
        return {(r["lam"], r["contrast"]) for r in csv.DictReader(f)}


def evaluate_seed(seed: int, device: str, arms=FULL_ARMS, smoke: bool = False, batch: int = 8) -> Path:
    import torch

    from carinthia import load_index, load_pair, load_split, load_split_items

    csplit = load_split(f"C_seed{seed}.json")
    items = load_split_items(csplit["source"]["file"], csplit["source"]["part"], load_index())
    cells = ng.grid(csplit)
    if smoke:
        items = [next(it for it in items if it.cls == c) for c in ("3", "6", "4")]
        cells = cells[:1] + cells[1:2]
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    per_csv = NOISE_DIR / (f"smoke_seed{seed}_per_image.csv" if smoke else f"seed{seed}_per_image.csv")
    if smoke and per_csv.exists():
        per_csv.unlink()
    done = done_cells(per_csv)
    models = {}
    for bb, ad in arms:
        models[f"{bb}/{ad}"] = load_arm(bb, ad, seed, device)
    print(f"seed {seed}: {len(models)} arms, {len(items)} test images, {len(cells)} cells, {len(done)} cells already done",
          flush=True)
    pairs = {it.image_id: load_pair(it) for it in items}
    new_file = not per_csv.exists()
    with open(per_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_COLS)
        if new_file:
            w.writeheader()
        for lam, con in cells:
            key = ("inf" if lam is None else str(float(lam)), str(con))
            if key in done:
                continue
            t0 = time.perf_counter()
            rows = []
            for i in range(0, len(items), batch):
                chunk = items[i:i + batch]
                deg = [ng.degrade(pairs[it.image_id][0], pairs[it.image_id][1], it.image_id, lam, con) for it in chunk]
                imgs = [d[0] for d in deg]
                for arm, (model, pm) in models.items():
                    for it, (img, info), pred in zip(chunk, deg, predict_batch(model, pm, imgs, device)):
                        gt = pairs[it.image_id][1]
                        rows.append(dict(arm=arm, image=it.image_id, cls=it.cls, lam=key[0], contrast=con,
                                         lambda_mean=info["lambda_mean"], snr4=info["snr4"], snr9=info["snr9"],
                                         iou=ev.iou(pred, gt), dice=ev.dice(pred, gt), pred_area=int(pred.sum())))
            w.writerows(rows); f.flush()
            print(f"  cell lam={key[0]:>5s} contrast={con:3d}: {len(rows)} predictions, {time.perf_counter() - t0:.0f} s", flush=True)
    del models
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return per_csv


def summarise(per_csvs: list[Path], out_csv: Path | None = OUT_CSV) -> list[dict]:
    """Per-image rows -> one row per (arm, seed, cell); macro over classes 1/3/4, fpr_clean over class 6."""
    by = defaultdict(list)
    for p in per_csvs:
        seed = int(p.name.split("seed")[1].split("_")[0])
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by[(r["arm"], seed, r["lam"], r["contrast"])].append(r)
    ver = ng.snr_version()
    out = []
    for (arm, seed, lam, con), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "inf",
                                                                       float(kv[0][2]) if kv[0][2] != "inf" else 0,
                                                                       -int(kv[0][3]))):
        recs = [dict(cls=r["cls"], iou=float(r["iou"]), dice=float(r["dice"]), pred_area=float(r["pred_area"])) for r in rs]
        agg = ev.aggregate_by_class(recs, metrics=("iou", "dice"), macro_classes=ev.MAIN_MACRO_CLASSES,
                                    clean_classes=ev.CLEAN_CLASSES)
        defect = [r for r in rs if r["cls"] not in ev.CLEAN_CLASSES]
        s4 = [float(r["snr4"]) for r in defect if r["snr4"] not in ("", "nan")]
        s9 = [float(r["snr9"]) for r in defect if r["snr9"] not in ("", "nan")]
        lm = [float(r["lambda_mean"]) for r in rs if r["lambda_mean"] not in ("", "nan")]
        bb, ad = arm.split("/")
        out.append(dict(run_id=f"{bb}_{ad}_full_s{seed}_lam{lam}_c{con}", seed=seed, backbone=bb, adapt=ad, shot="full",
                        lam=lam, contrast=con, n_images=len(rs), lambda_mean=round(float(np.mean(lm)), 3) if lm else "",
                        snr4_median=round(float(np.median(s4)), 4) if s4 else "",
                        snr9_median=round(float(np.median(s9)), 4) if s9 else "",
                        dice_macro=round(agg["macro"]["dice"], 4), iou_macro=round(agg["macro"]["iou"], 4),
                        dice_micro=round(agg["micro"]["dice"], 4),
                        fpr_clean=round(agg["fpr_clean"], 4) if not math.isnan(agg["fpr_clean"]) else "", snr_version=ver))
    if out_csv is not None and out:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=GRID_COLS); wr.writeheader(); wr.writerows(out)
        print(f"wrote {out_csv.relative_to(REPO)} ({len(out)} rows)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", nargs="+", default=None, help="backbone/adapt pairs, e.g. dinov2_vitb14/lora")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(argv)
    arms = [tuple(x.split("/")) for x in a.arms] if a.arms else FULL_ARMS
    if a.smoke:
        p = evaluate_seed(a.seed[0], a.device, arms, smoke=True)
        for r in summarise([p], out_csv=None):
            print({k: r[k] for k in ("backbone", "adapt", "lam", "contrast", "n_images", "snr4_median", "dice_macro", "fpr_clean")})
        return 0
    paths = []
    for s in a.seed:
        paths.append(NOISE_DIR / f"seed{s}_per_image.csv" if a.summarise_only else evaluate_seed(s, a.device, arms))
    summarise([p for p in paths if p.is_file()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
