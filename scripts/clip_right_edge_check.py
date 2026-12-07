"""scripts/clip_right_edge_check.py — CLIP linear-head clean-image false alarms without the right 48 px (CPU only).

    python scripts/clip_right_edge_check.py    # -> results/raw_csv/clip_right_edge.csv (+ printed summary)

Why: 93-98 % of the CLIP linear-head false-alarm pixels on clean test images lie in the right-most 48 px
(results/figures/qual_failure_clip.png). Supplementary diagnostic only: no retraining, the loading rule is unchanged.
For every CLIP linear-head run (shots 1/4/10/full x seeds 0-2; k-shot = last.pt, full = best.pt, i.e. the main-table
rule) and every clean (class 6) test image of its split, four image-level false-alarm flags:
  base     the normal prediction (must reproduce fpr_clean in segmentation.csv)
  masked   same prediction, false-alarm pixels in the right-most 48 columns ignored (evaluation mask)
  cropped  the image is cropped by 48 more columns on the right BEFORE the model (476 -> 428 px, reflect-padded to the
           patch multiple like every input), so the model never sees that strip
  nopad    the image is cropped to the largest patch multiple (476 -> 464 px for patch 16), so the input needs NO
           padding (tests the hint that 476 is not a multiple of 16: every normal CLIP input carries 4 reflect-padded
           columns at the right, and so does the 428-px crop)
`base` is a CPU (fp32) recompute; the GPU (bf16) fpr_clean of segmentation.csv is printed next to it.
CSV: one row per (run, image) with the false-alarm area under each variant.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_qual_figs as q  # noqa: E402  (sets TORCH_HOME / HF cache, offline)

import train  # noqa: E402
from carinthia import CarinthiaSeg, load_index, load_split_items  # noqa: E402

STRIP = 48
OUT_CSV = q.REPO / "results" / "raw_csv" / "clip_right_edge.csv"
SEG_CSV = q.REPO / "results" / "raw_csv" / "segmentation.csv"


def runs():
    for shot in ("1", "4", "10", "full"):
        for s in (0, 1, 2):
            name = f"clip_vitb16_linear_head_{shot}_s{s}" + ("" if shot == "full" else f"_ss{s}")
            yield name, shot, s, ("best.pt" if shot == "full" else "last.pt")


def load(run: str, ckpt: str):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(q.RUNS / run / "config.yaml")
    cfg.pretrained = True
    model = train.build_model(cfg)[0]
    train.load_state(model, q.RUNS / run / ckpt, torch.device("cpu"))
    return model.eval(), int(cfg.backbone.pad_multiple)


@torch.no_grad()
def prob(model, x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(train.forward_model(model, x[None]).float())[0, 0]


def main() -> int:
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "8")))
    t0 = time.perf_counter()
    index = load_index()
    rows = []
    for run, shot, seed, ckpt in runs():
        model, pm = load(run, ckpt)
        clean = sorted((it for it in load_split_items(f"A_seed{seed}.json", "test", index) if it.cls == q.CLEAN),
                       key=lambda it: it.image_id)
        for it in clean:
            s = CarinthiaSeg([it], pm)[0]
            v = s["valid"][0]
            h, w = int(v.any(dim=1).sum()), int(v.any(dim=0).sum())
            p = prob(model, s["image"])[:h, :w].numpy() > 0.5
            w2 = w - STRIP
            xc = s["image"][:, :h, :w2]
            ph, pw = (-h) % pm, (-w2) % pm
            xc = F.pad(xc[None], (0, pw, 0, ph), mode="reflect")[0]
            pc = prob(model, xc)[:h, :w2].numpy() > 0.5
            w3 = (w // pm) * pm
            xn = s["image"][:, :h, :w3]
            if h % pm:
                xn = F.pad(xn[None], (0, 0, 0, (-h) % pm), mode="reflect")[0]
            pn = prob(model, xn)[:h, :w3].numpy() > 0.5
            rows.append(dict(run=run, shot=shot, seed=seed, ckpt=ckpt, image=it.image_id, width=w,
                             fp_area_base=int(p.sum()), fp_area_masked=int(p[:, :w2].sum()), fp_area_cropped=int(pc.sum()),
                             nopad_width=w3, fp_area_nopad=int(pn.sum()), fp_area_nopad_right48=int(pn[:, w3 - STRIP:].sum())))
        del model
        print(f"  {run}: {len(clean)} clean images, {time.perf_counter() - t0:.0f} s", flush=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    print("\nrun | fpr_clean base (GPU csv) -> masked right 48 px -> input cropped 48 px -> no-pad crop | median FP area base -> no-pad")
    seg = {}
    with open(SEG_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["backbone"] == "clip_vitb16" and r["adapt"] == "linear_head" and not r.get("variant", ""):
                seg[(str(r["shot"]), int(r["seed"]))] = float(r["fpr_clean"])
    for run, shot, seed, _ in runs():
        rs = [r for r in rows if r["run"] == run]
        f = {k: np.mean([r[f"fp_area_{k}"] > 0 for r in rs]) for k in ("base", "masked", "cropped", "nopad")}
        print(f"{run} | {f['base']:.3f} ({seg.get((shot, seed), float('nan')):.3f}) -> {f['masked']:.3f} -> {f['cropped']:.3f} "
              f"-> {f['nopad']:.3f} | {np.median([r['fp_area_base'] for r in rs]):.0f} -> "
              f"{np.median([r['fp_area_nopad'] for r in rs]):.0f} px")
    fa = sum(r["fp_area_nopad"] for r in rows)
    print(f"no-pad crop: share of FP px in its right-most {STRIP} px = {sum(r['fp_area_nopad_right48'] for r in rows) / max(fa, 1):.3f} ({fa} px)")
    print(f"wrote {OUT_CSV.relative_to(q.REPO)} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
