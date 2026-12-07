"""results/plot_dice_snr.py — main noise figure (Dice vs measured SNR) and the minimum credible SNR per arm.

    python results/plot_dice_snr.py      # reads results/raw_csv/noise_grid.csv
        -> results/figures/dice_vs_snr.png (+ .svg)     main figure: Dice vs SNR9 (CNR)
        -> results/figures/dice_vs_snr4.png             supplementary: Dice vs SNR4 + Rose line (not monotone)
        -> results/raw_csv/min_snr.csv                   one row per (arm, seed)
        -> results/raw_csv/min_snr_bootstrap.csv         one row per arm, 95% bootstrap CI
        -> results/figures/fpr_clean_vs_lambda.png       class-6 false alarms vs lambda

Minimum credible SNR: for one arm and seed, take every noisy cell (lam x contrast, 40 points) as
(log SNR4, Dice macro), fit an isotonic (non-decreasing) curve, and report the SNR4 at which the fitted curve reaches
FRACTION x the clean-cell Dice, by linear interpolation in log SNR. NaN if the curve never drops below the threshold
(model credible on the whole grid) and the grid minimum is reported in `snr4_min_grid`. Same for SNR9.
SNR9 = (mu_F - mu_B) / sigma_B is the PRIMARY axis. SNR4 = mu_F / sigma_B does not subtract
the substrate level; the contrast model compresses the image toward i_sub, so sigma_B scales by c while mu_F stays near
i_sub and SNR4 RISES as contrast falls -> Dice is not monotone in SNR4 (supplementary only; SNR4 is usable only at fixed
contrast, as in RoughBench). The Rose line (SNR4 = 5) is drawn on the supplementary figure only. Across seeds the
tables show mean +/- 95% CI (Student t); the 95% CI of the minimum credible SNR is the image-level bootstrap in
results/raw_csv/min_snr_bootstrap.csv (bootstrap_min_snr). Reference line: SNR4 = 5 (Rose criterion), shared with
RoughBench's bias maps. NIST reference bars: SNR range of NIST sets 1/2/3/5/6 at contrast
100% for a few noise indices (degrade/nist_reference.py; set 4, included from v1.2, is flagged approximate and not
used for the bars). Never hand-edit.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import mean_ci95  # noqa: E402
from plot_shot_curve import BACKBONE_COLOR, ADAPT_STYLE, arm_label  # noqa: E402

CSV = HERE / "raw_csv" / "noise_grid.csv"
OUT_FIG = HERE / "figures" / "dice_vs_snr.png"
OUT_MIN = HERE / "raw_csv" / "min_snr.csv"
FRACTION = 0.9
ROSE = 5.0


def load(path: Path = CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def isotonic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-decreasing least-squares fit of y on sorted x (pool-adjacent-violators)."""
    o = np.argsort(x)
    vals, wts = [], []
    for v in y[o]:
        vals.append(float(v)); wts.append(1.0)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2 = vals.pop(), wts.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2); wts[-1] += w2
    fit = np.repeat(vals, np.array(wts, int))
    out = np.empty_like(fit); out[o] = fit
    return out


def min_credible_snr(snr: np.ndarray, dice: np.ndarray, clean_dice: float, fraction: float = FRACTION) -> float:
    """SNR at which the isotonic Dice(log SNR) curve first reaches fraction x clean Dice (log-linear interpolation)."""
    ok = np.isfinite(snr) & np.isfinite(dice) & (snr > 0)
    s, d = np.log(snr[ok]), dice[ok]
    if len(s) < 2:
        return math.nan
    o = np.argsort(s)
    s, f = s[o], isotonic(s, d)[o]
    thr = fraction * clean_dice
    if f[0] >= thr:
        return math.nan                               # credible over the whole grid
    if f[-1] < thr:
        return math.inf                               # never credible on the grid
    j = int(np.argmax(f >= thr))
    s0, s1, f0, f1 = s[j - 1], s[j], f[j - 1], f[j]
    t = 0.0 if f1 == f0 else (thr - f0) / (f1 - f0)
    return float(np.exp(s0 + t * (s1 - s0)))


def per_arm(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["backbone"], r["adapt"], int(r["seed"]))].append(r)
    return by


def write_min_snr(rows: list[dict], out: Path = OUT_MIN) -> list[dict]:
    res = []
    for (bb, ad, seed), rs in sorted(per_arm(rows).items()):
        clean = [r for r in rs if r["lam"] == "inf"]
        noisy = [r for r in rs if r["lam"] != "inf"]
        if not clean or not noisy:
            continue
        cd = float(clean[0]["dice_macro"])
        d = np.array([float(r["dice_macro"]) for r in noisy])
        rec = dict(run_id=f"{bb}_{ad}_full_s{seed}_minsnr", seed=seed, backbone=bb, adapt=ad, shot="full",
                   fraction=FRACTION, clean_dice=round(cd, 4))
        for key in ("snr9", "snr4"):
            s = np.array([float(r[f"{key}_median"]) for r in noisy])
            v = min_credible_snr(s, d, cd)
            rec[f"min_{key}"] = "" if math.isnan(v) else ("inf" if math.isinf(v) else round(v, 3))
            rec[f"{key}_min_grid"] = round(float(np.nanmin(s)), 3)
        res.append(rec)
    if res:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
        print(f"wrote {out.relative_to(HERE.parent)} ({len(res)} rows)")
    return res


MACRO_CLASSES = ("1", "3", "4")
N_BOOT = 1000


def load_per_image(paths: list[Path]) -> dict:
    """{(backbone, adapt): {seed: dict(cls (n,), cells [(lam, contrast)], dice (n, c), snr4 (n, c), snr9 (n, c))}}
    from $RUNS/noise/seed{s}_per_image.csv; defect images of the macro classes only, clean cell first."""
    raw = defaultdict(lambda: defaultdict(dict))
    for p in paths:
        seed = int(p.name.split("seed")[1].split("_")[0])
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["cls"] in MACRO_CLASSES:
                    raw[(r["arm"], seed)][(r["lam"], r["contrast"])][r["image"]] = r
    out = defaultdict(dict)
    for (arm, seed), by_cell in raw.items():
        cells = sorted(by_cell, key=lambda c: (c[0] != "inf", float(c[0]) if c[0] != "inf" else 0.0, -int(c[1])))
        imgs = sorted(set.intersection(*(set(v) for v in by_cell.values())))
        get = lambda k: np.array([[float(by_cell[c][i][k] or "nan") for c in cells] for i in imgs])  # noqa: E731
        bb, ad = arm.split("/")
        out[(bb, ad)][seed] = dict(cls=np.array([by_cell[cells[0]][i]["cls"] for i in imgs]), cells=cells,
                                   dice=get("dice"), snr4=get("snr4"), snr9=get("snr9"))
    return out


def _macro_and_median(d: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resampled image indices -> per-cell (Dice macro over classes, median SNR4, median SNR9)."""
    cls = d["cls"][idx]
    dice = np.nanmean([np.nanmean(d["dice"][idx][cls == c], axis=0) for c in MACRO_CLASSES if (cls == c).any()], axis=0)
    return dice, np.nanmedian(d["snr4"][idx], axis=0), np.nanmedian(d["snr9"][idx], axis=0)


def bootstrap_min_snr(per_image: dict, n_boot: int = N_BOOT, seed: int = 0, fraction: float = FRACTION) -> list[dict]:
    """95% bootstrap CI of the arm's minimum credible SNR (mean over split seeds). Each replicate resamples
    the test images with replacement WITHIN each class and seed (class counts kept), recomputes the per-cell Dice macro
    and median SNR, the per-seed minimum credible SNR, and averages over seeds. Replicates where the curve never
    crosses the threshold count as the grid minimum (credible everywhere) or are dropped (never credible) and the
    number dropped is reported."""
    rng = np.random.default_rng(seed)
    res = []
    for (bb, ad), seeds in sorted(per_image.items()):
        est = {}
        for key, j in (("snr9", 2), ("snr4", 1)):
            reps, dropped = [], 0
            for b in range(n_boot + 1):                       # b = 0: the point estimate (no resampling)
                vals = []
                for s, d in seeds.items():
                    n = len(d["cls"])
                    if b == 0:
                        idx = np.arange(n)
                    else:
                        idx = np.concatenate([rng.choice(np.flatnonzero(d["cls"] == c), size=int((d["cls"] == c).sum()))
                                              for c in MACRO_CLASSES if (d["cls"] == c).any()])
                    m = _macro_and_median(d, idx)
                    v = min_credible_snr(m[j][1:], m[0][1:], m[0][0], fraction)
                    vals.append(float(np.nanmin(m[j][1:])) if math.isnan(v) else v)
                v = float(np.mean(vals))
                if b == 0:
                    est[key] = v
                elif math.isinf(v):
                    dropped += 1
                else:
                    reps.append(v)
            lo, hi = (np.percentile(reps, [2.5, 97.5]) if reps else (math.nan, math.nan))
            est.update({f"{key}_lo": float(lo), f"{key}_hi": float(hi), f"{key}_dropped": dropped})
        res.append(dict(backbone=bb, adapt=ad, n_seeds=len(seeds), fraction=fraction, n_boot=n_boot,
                        **{k: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else v) for k, v in est.items()}))
    return res


OUT_FIG4 = HERE / "figures" / "dice_vs_snr4.png"


def plot(rows: list[dict], out: Path = OUT_FIG, key: str = "snr9") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nist_ref = HERE / "raw_csv" / "nist_snr_reference.csv"
    fig, grid = plt.subplots(2, 1, figsize=(7.2, 6.6), facecolor="#fcfcfb", sharex="col",
                             gridspec_kw=dict(height_ratios=(1, 4), hspace=0.08))
    grid = grid.reshape(2, 1)
    arms = sorted({(r["backbone"], r["adapt"]) for r in rows})
    handles = {}
    for strip in grid[0]:   # NIST as a reference scale only, no model run on it
        strip.set_facecolor("#fcfcfb")
        ticks = []
        if nist_ref.exists():
            from degrade.nist_reference import reference_ticks

            ticks = reference_ticks(nist_ref, key)
        for k, (idx, lo, med, hi) in enumerate(ticks):
            strip.plot([lo, hi], [k, k], color="#6b6a66", lw=3, solid_capstyle="butt")
            strip.plot([med], [k], "|", color="#3b3a36", ms=7)
        strip.set_yticks(range(len(ticks)), [f"NIST noise {t[0]}" for t in ticks], fontsize=7, color="#6b6a66")
        strip.set_ylim(-0.7, len(ticks) - 0.3)
        strip.tick_params(axis="x", which="both", bottom=False)
        for s in ("top", "right", "bottom"):
            strip.spines[s].set_visible(False)
        if key == "snr4":
            strip.axvline(ROSE, color="#3b3a36", ls="--", lw=1)
    for ax in grid[1]:
        ax.set_facecolor("#fcfcfb")
        for bb, ad in arms:
            cells = defaultdict(list)
            for r in rows:
                if (r["backbone"], r["adapt"]) == (bb, ad) and r["lam"] != "inf":
                    cells[(r["lam"], r["contrast"])].append((float(r[f"{key}_median"]), float(r["dice_macro"])))
            pts = sorted((np.mean([s for s, _ in v]), mean_ci95([d for _, d in v])) for v in cells.values())
            if not pts:
                continue
            x = [p[0] for p in pts]
            y = [p[1].mean for p in pts]
            st = ADAPT_STYLE.get(ad, dict(ls="-", marker="o"))
            h, = ax.plot(x, y, color=BACKBONE_COLOR.get(bb, "#6b6a66"), lw=1.4, ms=3.5, alpha=0.9, ls=st["ls"],
                         marker=st["marker"])
            handles[arm_label(bb, ad)] = h
        ax.set_xscale("log")
        if key == "snr4":
            ax.axvline(ROSE, color="#3b3a36", ls="--", lw=1)
            ax.annotate("Rose criterion SNR4 = 5", (ROSE, 0.02), xycoords=("data", "axes fraction"), fontsize=8,
                        color="#3b3a36", ha="left", va="bottom", rotation=90)
        ax.set_xlabel(f"measured {key.upper()} (median over defect test images, log scale)", color="#3b3a36")
        ax.set_ylabel("Dice (mean of defect classes 1, 3, 4)", color="#3b3a36")
        ax.set_ylim(0, 1.0)
        ax.grid(color="#e6e5e0", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01))
    if key == "snr9":
        title = ("Carinthia-S split C: Dice vs measured SNR9 = CNR (all labels, mean over 3 repeats; 8 lambda x 5 contrasts)\n"
                 "Top: NIST mds2-3838 sets 1/2/3/5/6, contrast 100%: SNR9 range (bar), median (tick); reference scale only")
    else:
        title = ("Supplementary: Dice vs measured SNR4 = mu_F / sigma_B (same runs). Not monotone: SNR4 does not subtract the\n"
                 "substrate level, so lowering contrast shrinks sigma_B while mu_F stays near it and SNR4 rises; SNR4 is\n"
                 "usable only at fixed contrast. Rose line SNR4 = 5; Carinthia SNR9 spans 0.19-0.96 (main figure).")
    fig.suptitle(title, fontsize=8.5, color="#3b3a36")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.87 if key == "snr9" else 0.85, bottom=0.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    print(f"wrote {out.relative_to(HERE.parent)} (+ .svg)")
    return out


OUT_BOOT = HERE / "raw_csv" / "min_snr_bootstrap.csv"
OUT_FPR = HERE / "figures" / "fpr_clean_vs_lambda.png"


def plot_fpr(rows: list[dict], out: Path = OUT_FPR) -> Path:
    """class-6 images have no foreground, so no SNR -> fpr_clean against nominal lambda, one panel per
    contrast, mean over seeds; the clean (un-degraded) value is the dotted line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cons = sorted({int(r["contrast"]) for r in rows if r["lam"] != "inf"}, reverse=True)
    fig, axes = plt.subplots(1, len(cons), figsize=(3.0 * len(cons), 3.4), facecolor="#fcfcfb", sharey=True, squeeze=False)
    handles = {}
    for ax, con in zip(axes[0], cons):
        ax.set_facecolor("#fcfcfb")
        for bb, ad in sorted({(r["backbone"], r["adapt"]) for r in rows}):
            sel = [r for r in rows if (r["backbone"], r["adapt"]) == (bb, ad) and r["fpr_clean"] != ""]
            by = defaultdict(list)
            for r in sel:
                if r["lam"] != "inf" and int(r["contrast"]) == con:
                    by[float(r["lam"])].append(float(r["fpr_clean"]))
            if not by:
                continue
            xs = sorted(by)
            st = ADAPT_STYLE.get(ad, dict(ls="-", marker="o"))
            h, = ax.plot(xs, [np.mean(by[x]) for x in xs], color=BACKBONE_COLOR.get(bb, "#6b6a66"), lw=1.3, ms=3.5,
                         ls=st["ls"], marker=st["marker"])
            handles[arm_label(bb, ad)] = h
        ax.set_xscale("log")
        ax.set_title(f"contrast {con}%", fontsize=9, color="#3b3a36")
        ax.set_xlabel("lambda (electrons / px at 1.0)", fontsize=8, color="#3b3a36")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(color="#e6e5e0", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("false-alarm rate on defect-free images (class 6)", fontsize=8, color="#3b3a36")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Defect-free (class 6) test images under noise: image-level false-alarm rate vs lambda (larger = cleaner)",
                 fontsize=10, color="#3b3a36")
    fig.tight_layout(rect=(0, 0.16, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    print(f"wrote {out.relative_to(HERE.parent)} (+ .svg)")
    return out


def main() -> int:
    rows = load()
    write_min_snr(rows)
    plot(rows, OUT_FIG, "snr9")
    plot(rows, OUT_FIG4, "snr4")
    plot_fpr(rows)
    sys.path.insert(0, str(HERE.parent))
    from semfm_paths import RUNS

    paths = sorted((RUNS / "noise").glob("seed[0-9]_per_image.csv"))
    if paths:
        res = bootstrap_min_snr(load_per_image(paths))
        with open(OUT_BOOT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
        print(f"wrote {OUT_BOOT.relative_to(HERE.parent)} ({len(res)} arms, {N_BOOT} bootstrap replicates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
