"""results/plot_shot_curve.py — shot curve (metric vs k-shot) from results/raw_csv/segmentation.csv.

    python results/plot_shot_curve.py                       # -> results/figures/shot_curve_v0.png (+ .svg)
    python results/plot_shot_curve.py --metric iou_macro --out results/figures/shot_curve_iou.png

One panel per metric (default: Dice macro and BF1@2px macro over the main classes 1/3/4), x = shot (1, 4, 10, full)
on an ordinal axis, one line per (backbone, adapt); points are the mean over seeds with 95% CI error bars (Student t,
eval.mean_ci95), n annotated whenever it is not 3 (the default seed count). Colours follow the entity (a fixed backbone -> hue, adapt -> line style map),
never the series rank, so adding arms does not repaint the others. Classical baselines (no training) are drawn as a
flat dashed reference line. Never hand-edit the figure; rerun after new CSV rows.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import mean_ci95  # noqa: E402

CSV = HERE / "raw_csv" / "segmentation.csv"
OUT = HERE / "figures" / "shot_curve_v0.png"
SHOTS = ("1", "4", "10", "full")
MAIN_SEEDS = {0, 1, 2}   # main curve: seeds 0-2
# Fixed assignment (dataviz palette, light surface). New backbones get the next unused slot, appended here by hand.
BACKBONE_COLOR = {"imagenet_vitb16": "#2a78d6", "dinov2_vitb14": "#eb6834", "dinov3_vitb16": "#1baf7a",
                  "clip_vitb16": "#eda100", "sam2_hiera_l": "#e87ba4", "mae_carinthia": "#008300", "resnet50": "#6b6a66"}
ADAPT_STYLE = {"linear_head": dict(ls="-", marker="o"), "lora": dict(ls="--", marker="s"),
               "encoder_ft": dict(ls="-.", marker="^"), "full_ft": dict(ls=":", marker="D")}
BASELINES = {"sauvola"}
# One name per model and per method, the same as in the tables and on the documentation pages
# (results/make_leaderboard.py, scripts/readme_style.py; tests/test_figure_names.py keeps the three in step).
MODEL_NAME = {"sauvola": "Sauvola", "resnet50": "ResNet-50 + UPerNet", "sam2_hiera_l": "SAM2",
              "imagenet_vitb16": "ViT (ImageNet)", "dinov2_vitb14": "DINOv2", "dinov3_vitb16": "DINOv3",
              "clip_vitb16": "CLIP", "mae_carinthia": "MAE (Carinthia)"}
METHOD_NAME = {"zero_shot": "zero-shot", "linear_head": "linear head", "lora": "LoRA",
               "encoder_ft": "encoder fine-tuning", "full_ft": "full fine-tuning"}
_OVER = "(mean of defect classes 1, 3, 4)"
LABEL = {"dice_macro": f"Dice {_OVER}", "iou_macro": f"IoU {_OVER}", "bf1_macro": f"BF1@2px {_OVER}",
         "assd_macro": f"ASSD px {_OVER}"}


def arm_label(backbone: str, adapt: str) -> str:
    """Legend name of one setup, for example "SAM2, encoder fine-tuning"."""
    return f"{MODEL_NAME.get(backbone, backbone)}, {METHOD_NAME.get(adapt, adapt)}"


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(str(r.get("placeholder", "")).strip().lower() in ("true", "1") for r in rows):
        raise ValueError(f"{path}: contains placeholder rows (placeholder rows are STOP markers, not results)")
    return rows


def curves(rows: list[dict], metric: str) -> dict[tuple[str, str], dict[str, tuple[float, float, int]]]:
    """(backbone, adapt) -> shot -> (mean, ci95, n)."""
    vals: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = r.get(metric, "")
        if v in ("", "nan") or r.get("variant", ""):   # ablation / alternative-prompt rows never enter the main curve
            continue
        if int(r.get("seed", 0)) not in MAIN_SEEDS:     # main curve uses seeds 0-2 only (1-shot seeds 3-4 = supplementary tables)
            continue
        vals[(r["backbone"], r["adapt"])][str(r["shot"])].append(float(v))
    out = {}
    for key, by_shot in vals.items():
        out[key] = {}
        for shot, xs in by_shot.items():
            mc = mean_ci95(xs)
            out[key][shot] = (mc.mean, 0.0 if math.isnan(mc.ci95) else mc.ci95, mc.n)
    return out


def plot(rows: list[dict], metrics: list[str], out: Path, title: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    one = len(metrics) == 1      # a single panel is narrow: legend in 2 columns below it, title on two lines
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 5.2 if one else 4.0), squeeze=False,
                             facecolor="#fcfcfb")
    xs = {s: i for i, s in enumerate(SHOTS)}
    handles = {}
    for ax, metric in zip(axes[0], metrics):
        ax.set_facecolor("#fcfcfb")
        cv = curves(rows, metric)
        n_at: dict[int, set[int]] = {}
        for (bb, ad), by_shot in sorted(cv.items()):
            if bb in BASELINES or ad == "zero_shot":    # no training -> flat reference line, label on opposite sides
                m = by_shot.get("full")
                if m:
                    zs = ad == "zero_shot"
                    ax.axhline(m[0], color=BACKBONE_COLOR.get(bb, "#9a9890") if zs else "#9a9890", ls=":" if zs else "--",
                               lw=1.2, zorder=1)
                    ax.annotate(f"{arm_label(bb, ad)} (no training)" if zs else f"{MODEL_NAME.get(bb, bb)} (classical, no training)",
                                (-0.28 if zs else 3.02, m[0]), fontsize=8, color="#6b6a66",
                                va="top" if zs else "bottom", ha="left" if zs else "right")
                continue
            pts = [(xs[s], *by_shot[s]) for s in SHOTS if s in by_shot]
            if not pts:
                continue
            color = BACKBONE_COLOR.get(bb, "#6b6a66")
            style = ADAPT_STYLE.get(ad, dict(ls="-", marker="o"))
            x, y, e, n = zip(*pts)
            h = ax.errorbar(x, y, yerr=e, color=color, lw=2, ms=7, capsize=3, markeredgecolor="#fcfcfb", markeredgewidth=1.5, zorder=3, **style)
            handles[arm_label(bb, ad)] = h
            for xi, ni in zip(x, n):
                n_at.setdefault(xi, set()).add(ni)
        for xi, ns in sorted(n_at.items()):   # one label per shot column; default is 3 seeds (1-shot n=5)
            if ns != {3}:
                ax.annotate("n=" + "/".join(str(v) for v in sorted(ns)), (xi, 0.015), xycoords=("data", "axes fraction"),
                            fontsize=7.5, color="#6b6a66", ha="center", va="bottom")
        ax.set_xticks(range(len(SHOTS)), [s if s != "full" else "all" for s in SHOTS])
        ax.set_xlim(-0.3, len(SHOTS) - 0.7)
        ax.set_ylabel(LABEL.get(metric, metric), color="#3b3a36")
        ax.set_xlabel("labelled training images per class", color="#3b3a36")
        if not metric.startswith("assd"):
            ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c3c2b7")
        ax.tick_params(colors="#3b3a36")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2 if one else min(4, len(handles)),
                   frameon=False, bbox_to_anchor=(0.5, -0.01 if one else -0.02), fontsize=8)
    default = ("Carinthia-S: score against the number of labelled images (split A," + ("\n" if one else " ")
               + "mean ± 95% CI over repeats; n=3 unless marked)")
    fig.suptitle(title or default, color="#3b3a36", fontsize=11)
    fig.tight_layout(rect=(0, 0.27, 1, 0.97) if one else (0, 0.08, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--metric", nargs="+", default=["dice_macro", "bf1_macro"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    rows = load_rows(a.csv)
    if not rows:
        print("no rows"); return 1
    p = plot(rows, a.metric, a.out, a.title)
    arms = sorted({(r["backbone"], r["adapt"]) for r in rows})
    print(f"wrote {p} and {p.with_suffix('.svg')} | {len(rows)} rows | arms: {', '.join(f'{b}/{a}' for b, a in arms)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
