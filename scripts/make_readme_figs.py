"""scripts/make_readme_figs.py — every figure, animation and the headline block of README.md (light + dark).

    python scripts/make_readme_figs.py charts          # CSV only, seconds: pipeline, curves, MIIC, curve animation, headline
    python scripts/make_readme_figs.py qual            # CPU inference from saved checkpoints (minutes): hero, failures,
                                                       #   noise and shot animations; predictions cached in $RUNS/readme_cache
    python scripts/make_readme_figs.py all
    python scripts/make_readme_figs.py --check         # README headline block up to date? (exit 1 if not)

Outputs go to docs/readme/<name>_{light,dark}.{png,svg,gif}; the README shows them with <picture> so GitHub picks the
file that matches the reader's theme. Look and sizes come from scripts/readme_style.py.

Rules (same as the rest of the repository)
  * Every number drawn or written comes from results/raw_csv/ (or, for image panels, from a prediction of a saved
    checkpoint whose per-image metric is cross-checked against results/raw_csv/per_image or $RUNS/noise). Nothing is
    typed in by hand.
  * Mean ± 95% CI half-width over seeds 0-2 (Student t). Comparative words come from CI overlap only: "higher" /
    "lower" when the 95% CIs do not overlap, otherwise "comparable".
  * Image panels show Carinthia-S only (CC BY 4.0, credited in the README). MIIC images never appear; MIIC results
    are charts only.
  * Image selection is a fixed rule (scripts/make_qual_figs.select_images / make_qual_clip.pick_clean), never hand-picked.
  * Inference runs on the CPU (no GPU), with the main-table checkpoint rule: k-shot = last.pt, full shot = best.pt.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO, HERE, REPO / "results", REPO / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import readme_style as st  # noqa: E402
from eval import mean_ci95  # noqa: E402

RAW = REPO / "results" / "raw_csv"
README = REPO / "README.md"
MAIN_SEEDS = {0, 1, 2}
SHOTS = ("1", "4", "10", "full")
THEMES = ("light", "dark")
HEAD_BEGIN, HEAD_END = "<!-- HEADLINE:BEGIN -->", "<!-- HEADLINE:END -->"

# Arms drawn in the curves: one panel for frozen linear heads, one for fine-tuned arms (<= 6 lines per panel).
LINEAR_ARMS = [("imagenet_vitb16", "linear_head"), ("dinov2_vitb14", "linear_head"), ("dinov3_vitb16", "linear_head"),
               ("clip_vitb16", "linear_head")]
TUNED_ARMS = [("sam2_hiera_l", "encoder_ft"), ("sam2_hiera_l", "lora"), ("dinov2_vitb14", "lora"),
              ("dinov3_vitb16", "lora"), ("imagenet_vitb16", "full_ft"), ("mae_carinthia", "full_ft")]
NOISE_TUNED = [("sam2_hiera_l", "encoder_ft"), ("dinov2_vitb14", "lora"), ("dinov3_vitb16", "lora"),
               ("imagenet_vitb16", "full_ft"), ("mae_carinthia", "full_ft"), ("resnet50", "full_ft")]


# =========================================================================== data
def read_csv(name: str) -> list[dict]:
    with open(RAW / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(str(r.get("placeholder", "")).strip().lower() in ("true", "1") for r in rows):
        raise ValueError(f"{name}: placeholder rows are not results")
    return rows


def seg_stats(metric: str = "iou_macro") -> dict[tuple[str, str], dict[str, object]]:
    """(backbone, adapt) -> shot -> MeanCI over seeds 0-2, main setting only (no variant rows)."""
    vals: dict = defaultdict(lambda: defaultdict(list))
    for r in read_csv("segmentation.csv"):
        if r.get("variant", "") or int(r["seed"]) not in MAIN_SEEDS or r.get(metric, "") in ("", "nan"):
            continue
        vals[(r["backbone"], r["adapt"])][r["shot"]].append(float(r[metric]))
    return {k: {s: mean_ci95(v) for s, v in d.items()} for k, d in vals.items()}


def noise_stats(contrast: int = 100) -> dict[tuple[str, str], list[tuple[float, float, object]]]:
    """(backbone, adapt) -> [(lam, mean SNR9 over seeds, MeanCI of Dice macro), ...] at `contrast`, clean cell first
    (lam = inf), then decreasing lam (= increasing noise)."""
    by: dict = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for r in read_csv("noise_grid.csv"):
        if int(r["contrast"]) != contrast or int(r["seed"]) not in MAIN_SEEDS:
            continue
        s, d = by[(r["backbone"], r["adapt"])][float(r["lam"])]
        s.append(float(r["snr9_median"])); d.append(float(r["dice_macro"]))
    return {k: [(lam, float(np.mean(s)), mean_ci95(d)) for lam, (s, d) in sorted(v.items(), key=lambda kv: -kv[0])]
            for k, v in by.items()}


def miic_stats() -> dict[tuple[str, str], object]:
    """(backbone, adapt) -> MeanCI of image AUROC, clean protocol, seeds 0-2 (adapt knn_frozen / knn_frozen_tok64)."""
    by = defaultdict(list)
    for r in read_csv("anomaly_miic.csv"):
        if r["protocol"] == "clean" and int(r["seed"]) in MAIN_SEEDS:
            by[(r["backbone"], r["adapt"])].append(float(r["image_auroc"]))
    return {k: mean_ci95(v) for k, v in by.items()}


def interval(m) -> tuple[float, float]:
    if hasattr(m, "_lo"):                                   # asymmetric (bootstrap) interval
        return m._lo, m._hi
    h = m.ci95 if math.isfinite(m.ci95) else 0.0
    return m.mean - h, m.mean + h


def compare(a, b) -> str:
    """CI-overlap wording: 'higher' / 'lower' only when the 95% CIs do not overlap, else 'comparable'."""
    (alo, ahi), (blo, bhi) = interval(a), interval(b)
    if alo > bhi:
        return "higher"
    if ahi < blo:
        return "lower"
    return "comparable"


def fmt(m, d: int = 3) -> str:
    return f"{m.mean:.{d}f} ± {m.ci95:.{d}f}"


# =========================================================================== home page blocks (README, generated)
CHOICE_BEGIN, CHOICE_END = "<!-- CHOICE:BEGIN -->", "<!-- CHOICE:END -->"
DOC = {1: "docs/03_q1_labelled_images.md", 2: "docs/04_q2_in_domain_pretraining.md", 3: "docs/05_q3_false_alarms.md",
       4: "docs/06_q4_image_noise.md", 5: "docs/07_q5_grouping_without_labels.md", 6: "docs/08_q6_other_dataset.md"}
TERMS = "docs/02_models_and_terms.md#terms"
IOU_AXIS = "IoU, mean of defect classes 1, 3, 4"      # the wording of the documentation pages, not "macro"
SHORT = {"sam2_hiera_l": "SAM2", "dinov2_vitb14": "DINOv2", "dinov3_vitb16": "DINOv3", "clip_vitb16": "CLIP",
         "imagenet_vitb16": "ViT (ImageNet)", "mae_carinthia": "MAE (Carinthia)", "resnet50": "ResNet-50 + UPerNet",
         "sauvola": "Sauvola", "row_mean_intensity": "row-mean brightness"}
PLAIN = {"linear_head": "linear head", "lora": "LoRA", "encoder_ft": "encoder fine-tuning", "full_ft": "full fine-tuning",
         "zero_shot": "no training", "none": "", "knn_frozen": ""}


def tied_with_best(stats: dict, lower_better: bool = False) -> list:
    """Keys whose 95% CI overlaps the best mean's CI, best first (CI-overlap rule)."""
    best = (min if lower_better else max)(stats, key=lambda k: stats[k].mean)
    keys = [k for k in stats if compare(stats[k], stats[best]) == "comparable"]
    return sorted(keys, key=lambda k: stats[k].mean, reverse=not lower_better)


def prose(arm) -> str:
    """A setup's name inside a sentence: 'DINOv3 with LoRA', 'the DINOv2 linear head' (tables: 'DINOv3, LoRA')."""
    b, a = arm
    return f"the {SHORT.get(b, b)} linear head" if a == "linear_head" else f"{SHORT.get(b, b)} with {PLAIN.get(a, a)}"


def setups(arms) -> str:
    """[(backbone, adapt), ...] -> 'SAM2, LoRA or encoder fine-tuning<br>DINOv2, LoRA': one line per model (same names
    as the result tables), order kept."""
    groups: dict[str, list[str]] = {}
    for b, a in arms:
        groups.setdefault(SHORT.get(b, b), [])
        if PLAIN.get(a, a):
            groups[SHORT.get(b, b)].append(PLAIN.get(a, a))
    return "<br>".join(f"{m}, {' or '.join(ad)}" if ad else m for m, ad in groups.items())


class _CI:                                              # a (value, lo, hi) triple as a MeanCI-like object for compare()
    def __init__(self, v, lo, hi):
        self.mean, self.ci95, self._lo, self._hi = v, max(v - lo, hi - v), lo, hi


def train_hours() -> dict[tuple[str, str, str], float]:
    """(backbone, adapt, shot) -> mean GPU-hours per training run (seeds 0-2), from segmentation.csv."""
    by = defaultdict(list)
    for r in read_csv("segmentation.csv"):
        if int(r["seed"]) in MAIN_SEEDS and not r.get("variant", "") and r.get("train_gpu_hours", "") != "":
            by[(r["backbone"], r["adapt"], str(r["shot"]))].append(float(r["train_gpu_hours"]))
    return {k: sum(v) / len(v) for k, v in by.items()}


WORD = {2: "two", 3: "three", 4: "four", 5: "five"}
TIMES = {1: "once", 2: "twice", 3: "three times", 4: "four times"}


def false_alarm_counts(arm, shot: str) -> list[tuple[int, int]]:
    """[(defect-free test images with a false alarm, defect-free test images), ...] per repeat (seeds 0-2) of `arm`."""
    out = {}
    for r in read_csv("segmentation.csv"):
        if ((r["backbone"], r["adapt"]) == tuple(arm) and str(r["shot"]) == shot and int(r["seed"]) in MAIN_SEEDS
                and not r.get("variant", "") and r.get("fpr_clean", "") != ""):
            n = int(float(r["n_clean"]))
            out[int(r["seed"])] = (round(float(r["fpr_clean"]) * n), n)
    return [out[k] for k in sorted(out)]


def unstable_at_one(arm) -> bool:
    """True when exactly one repeat at 1 image per class has false alarms on >= 90 % of the defect-free images and the
    other repeats on at most one image."""
    c = false_alarm_counts(arm, "1")
    high = [k for k, n in c if k >= 0.9 * n]
    return len(c) >= 3 and len(high) == 1 and all(k <= 1 for k, n in c if k < 0.9 * n)


def worst_from_four(arm) -> int:
    """The largest number of false-alarm images in any repeat at 4, 10 or all labelled images per class."""
    return max(k for s in ("4", "10", "full") for k, _ in false_alarm_counts(arm, s))


def headline() -> str:
    """The three conclusions on the home page, first person, at most one number per sentence."""
    seg = seg_stats("iou_macro")
    fpr = seg_stats("fpr_clean")[("sam2_hiera_l", "zero_shot")]["full"].mean
    zs, ft1 = seg[("sam2_hiera_l", "zero_shot")]["full"], seg[("sam2_hiera_l", "encoder_ft")]["1"]
    ftall = seg[("sam2_hiera_l", "encoder_ft")]["full"]
    mae, inet = seg[("mae_carinthia", "full_ft")], seg[("imagenet_vitb16", "full_ft")]
    q2 = [compare(mae[s], inet[s]) for s in SHOTS]
    never_better = "higher" not in q2
    jump = compare(ft1, zs) == "higher"
    enc = ("sam2_hiera_l", "encoder_ft")
    sam2 = ("What surprised me most was SAM2. "
            + ("Used as it comes, it raised a false alarm on every defect-free image, which makes it useless. "
               if fpr == 1.0 else f"Used as it comes, it raised a false alarm on {fpr * 100:.0f}% of defect-free images. ")
            + (f"Give it one labelled image per defect class and its [score (IoU)]({TERMS}) jumps from {zs.mean:.2f} "
               f"to {ft1.mean:.2f}. One image makes that much difference. " if jump else
               f"One labelled image per defect class moves its [score (IoU)]({TERMS}) from {zs.mean:.2f} to "
               f"{ft1.mean:.2f}, a difference within the uncertainty. ")
            + ((f"One image is not yet reliable, though. In one of my {WORD[len(false_alarm_counts(enc, '1'))]} repeats it raised "
                "a false alarm on almost every defect-free image. "
                + ("From four images per class on, that problem was gone. " if worst_from_four(enc) == 0 else
                   "From four images per class on, it was at most one image. " if worst_from_four(enc) <= 1 else ""))
               if jump and unstable_at_one(enc) else "")
            + f"With every label it reaches {ftall.mean:.2f}. [Question 1]({DOC[1]}), [question 3]({DOC[3]})")
    tally = ", ".join(f"{w} {TIMES[q2.count(c)]}" for c, w in (("higher", "higher"), ("comparable", "about the same"),
                                                               ("lower", "lower")) if q2.count(c))
    pre = (("Pre-training on SEM images did not help. " if never_better else "Pre-training on SEM images helped only sometimes. ")
           + "I gave one model a head start on the SEM images alone, without labels. "
           + ("It never scored higher than the same model design with a head start on everyday photos. "
              f"Across {WORD[len(q2)]} amounts of labels: {tally}. " if never_better
              else f"Against the same model design with a head start on everyday photos, across {WORD[len(q2)]} "
                   f"amounts of labels it scored {tally}. ")
           + f"[Question 2]({DOC[2]})")
    import make_leaderboard as lbm

    tolerant, accurate = lbm.noise_groups()
    both = [a for a in tolerant if a in accurate]
    rest = [a for a in tolerant if a not in accurate]
    lab = lambda arms: " and ".join(f"{SHORT[b]} with {PLAIN[ad]}" if ad != "linear_head" else f"the {SHORT[b]} linear head"  # noqa: E731
                                    for b, ad in arms)
    if not both:
        noise = ("The setups that cope best with noise are not the most accurate ones. "
                 f"{lab(rest)[0].upper() + lab(rest)[1:]} tolerate{'s' if len(rest) == 1 else ''} the most noise, and on "
                 "clean images none of them is in the best group. ")
    elif not rest:
        noise = ("The setups that cope best with noise are also among the most accurate ones. "
                 f"{lab(both)[0].upper() + lab(both)[1:]} {'is' if len(both) == 1 else 'are'} in the best group on both counts. ")
    else:
        word = "mostly not" if len(rest) > len(both) else "not always"
        noise = (f"The setups that cope best with noise are {word} the most accurate ones. "
                 f"{WORD.get(len(tolerant), str(len(tolerant))).capitalize()} setups tolerate the most noise. "
                 f"On clean images, {lab(rest)} {'is' if len(rest) == 1 else 'are'} less accurate than the best. "
                 f"{lab(both)[0].upper() + lab(both)[1:]} {'is the exception: it is' if len(both) == 1 else 'are the exceptions: they are'} "
                 "in the best group on both counts. ")
    noise += f"[Question 4]({DOC[4]})"
    return ("\n".join(f"{i}. {t}" for i, t in enumerate((sam2, pre, noise), start=1)) + "\n")


def choice_table() -> str:
    """'Which model for which situation', derived from the CSVs with the CI-overlap rule (never hand-filled)."""
    seg = seg_stats("iou_macro")
    at = lambda s: {a: d[s] for a, d in seg.items() if s in d and a[1] not in ("zero_shot", "none")}  # noqa: E731
    one, four, full = tied_with_best(at("1")), tied_with_best(at("4")), tied_with_best(at("full"))
    import make_leaderboard as lbm

    noisy, accurate = lbm.noise_groups()
    noisy_both = [a for a in noisy if a in accurate]
    mi = {b: m for (b, ad), m in miic_stats().items() if ad == "knn_frozen"}
    anom = tied_with_best(mi)
    ow = {b: m for (b, s), m in openworld_stats().items() if s == "balanced" and b != "row_mean_intensity"}
    grp = tied_with_best(ow)
    hours = train_hours()
    small = [a for a in four if a[0] != "sam2_hiera_l"]
    small = min(small, key=lambda a: hours.get((*a, "4"), math.inf)) if small else None
    sam_h = min(hours[(*a, "4")] for a in four if a[0] == "sam2_hiera_l" and (*a, "4") in hours)
    quiet = [a for a in one[1:] if a[1] == "lora" and a[0] != one[0][0]
             and all(k == 0 for k, _ in false_alarm_counts(a, "1"))]
    others = lambda x: f"{len(x) - 1} other setup{'s' if len(x) != 2 else ''}"  # noqa: E731
    other_models = [a for a in one[1:] if a[0] != one[0][0]]
    rows = [
        ("Only 1 labelled image per defect class", setups(one[:1]),
         f"Highest average at 1 image per class, but {others(one)} {'are' if len(one) != 2 else 'is'} comparable"
         + (f", {len(other_models)} of them from other models." if other_models and len(other_models) < len(one) - 1
            else ".")
         + (" Not yet reliable: in one of three repeats it raised a false alarm on almost every defect-free image."
            if unstable_at_one(one[0]) else "")
         + ((" " + " and ".join(prose(a) for a in quiet) + f" {'are' if len(quiet) > 1 else 'is'} comparable in IoU "
             "and raised no false alarm in any repeat.") if quiet else "")
         + f" [Question 3]({DOC[3]}).", 1),
        ("A few labelled images (4 per class)", setups(four),
         ("These are comparable at 4 images per class." if len(four) > 1 else "Highest at 4 images per class.")
         + " The others are lower than the best.", 1),
        ("Many labelled images (all of them)", setups(full),
         f"These {len(full)} are comparable with all labels"
         + (", including one that is not a foundation model." if any(a[0] == "resnet50" for a in full) else "."), 1),
        ("Noisy, fast scans", setups(noisy_both + [a for a in noisy if a not in noisy_both]),
         "Comparable at tolerating the most noise."
         + (f" Of these, only {' and '.join(prose(a) for a in noisy_both)} "
            f"{'is' if len(noisy_both) == 1 else 'are'} also comparable to the best on clean images."
            if noisy_both and len(noisy_both) < len(noisy) else
            " On clean images none of them is comparable to the best." if not noisy_both else ""), 4),
        ("No defect labels, only normal images (spot abnormal ones)", setups([(b, "") for b in anom]),
         "Comparable at telling normal from abnormal images, with no training.", 6),
        ("Sorting unlabelled images by defect type (known types, balanced set)", setups([(b, "") for b in grp]),
         "Comparable at grouping images by defect type with no labels, when given the true number of types.", 5),
    ]
    if small is not None:
        rows.append(("Little GPU time", setups([small]),
                     f"Comparable to SAM2 at 4 images per class. At that amount, one training run took about "
                     f"{100 * hours[(*small, '4')] / sam_h:.0f}% of the GPU time of a SAM2 run.", 1))
    out = ["| situation | setups to try | why | details |", "|---|---|---|---|"]
    out += [f"| {s} | {m} | {w} | [question {q}]({DOC[q]}) |" for s, m, w, q in rows]
    return "\n".join(out) + "\n"


def inject_block(text: str, block: str, begin: str, end: str) -> str:
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if not pat.search(text):
        raise ValueError(f"README has no {begin} ... {end} markers")
    nl = "\r\n" if "\r\n" in text else "\n"
    return pat.sub(lambda _: begin + nl + block.replace("\n", nl) + end, text)


def inject_headline(text: str, block: str) -> str:
    return inject_block(text, block, HEAD_BEGIN, HEAD_END)


def write_headline(check: bool = False) -> bool:
    raw = README.read_bytes().decode("utf-8")
    new = inject_block(inject_headline(raw, headline()), choice_table(), CHOICE_BEGIN, CHOICE_END)
    if check:
        return new == raw
    if new != raw:
        README.write_bytes(new.encode("utf-8"))
    print("README headline and model-choice blocks", "updated" if new != raw else "up to date")
    return True


# =========================================================================== charts (matplotlib)
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _shot_panel(ax, seg, arms, t, theme, upto: int = len(SHOTS), title="", label=True, legend_kw=None):
    xs = np.arange(len(SHOTS))
    ends = []
    for bb, ad in arms:
        d = seg.get((bb, ad), {})
        pts = [(i, d[s]) for i, s in enumerate(SHOTS[:upto]) if s in d]
        if not pts:
            continue
        c = st.backbone_color(bb, theme)
        x = np.array([p[0] for p in pts]); m = np.array([p[1].mean for p in pts]); h = np.array([p[1].ci95 for p in pts])
        sty = st.ADAPT_STYLE[ad]
        ax.fill_between(x, m - h, m + h, color=c, alpha=st.CI_ALPHA, lw=0)
        ax.plot(x, m, color=c, ls=sty["ls"], marker=sty["marker"], ms=st.MARKER * 0.8, lw=st.LW_DATA,
                markeredgecolor=t["surface"], markeredgewidth=0.8, zorder=3)
        ax.plot([], [], color=c, ls=sty["ls"], marker=sty["marker"], ms=st.MARKER * 0.8, label=st.arm_label(bb, ad))
    zs = seg.get(("sam2_hiera_l", "zero_shot"), {}).get("full")
    if zs is not None:
        ax.axhline(zs.mean, color=st.backbone_color("sam2_hiera_l", theme), lw=1.0, ls=(0, (1, 2.5)), zorder=1)
        ax.text(-0.2, zs.mean + 0.008, f"SAM2, zero-shot ({zs.mean:.2f})", fontsize=st.FS_NOTE, color=t["ink2"], va="bottom")
    if label:
        ax.legend(**(legend_kw or dict(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2, handlelength=2.6, columnspacing=1.4)))
    ax.set_xticks(xs, ["1", "4", "10", "all"])
    ax.set_xlim(-0.25, len(SHOTS) - 1 + 0.25)
    ax.set_xlabel("labelled training images per class")
    if title:
        ax.set_title(title)


def fig_shot_curve(theme: str) -> Path:
    plt = _plt(); t = st.use_theme(theme)
    seg = seg_stats("iou_macro")
    fig, axes = plt.subplots(1, 2, figsize=(st.CHART_W * 1.45, st.CHART_H * 1.05), sharey=True)
    _shot_panel(axes[0], seg, LINEAR_ARMS, t, theme, title="Frozen backbone + linear head")
    _shot_panel(axes[1], seg, TUNED_ARMS, t, theme, title="Fine-tuned (LoRA, encoder or full)")
    for ax in axes:                                  # both panels carry their own y-axis label and tick values
        ax.set_ylabel(IOU_AXIS); ax.tick_params(labelleft=True)
    axes[0].set_ylim(0.35, 0.95)
    fig.tight_layout(w_pad=2.0)
    p = st.save_png(fig, "shot_curve", theme); plt.close(fig)
    return p


def fig_noise(theme: str) -> Path:
    plt = _plt(); t = st.use_theme(theme)
    nz = noise_stats()
    fig, axes = plt.subplots(1, 2, figsize=(st.CHART_W * 1.45, st.CHART_H * 1.05), sharey=True)
    for ax, arms, title in ((axes[0], LINEAR_ARMS, "Frozen backbone + linear head"),
                            (axes[1], NOISE_TUNED, "Fine-tuned")):
        ends = []
        for bb, ad in arms:
            pts = nz.get((bb, ad))
            if not pts:
                continue
            c = st.backbone_color(bb, theme); sty = st.ADAPT_STYLE[ad]
            x = np.array([p[1] for p in pts]); m = np.array([p[2].mean for p in pts]); h = np.array([p[2].ci95 for p in pts])
            ax.fill_between(x, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=c, alpha=st.CI_ALPHA, lw=0)
            ax.plot(x, m, color=c, ls=sty["ls"], marker=sty["marker"], ms=st.MARKER * 0.7, lw=st.LW_DATA,
                    markeredgecolor=t["surface"], markeredgewidth=0.8, label=st.arm_label(bb, ad))
        ax.set_xlabel("measured SNR9 (median over test images)  →  cleaner")
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2, handlelength=2.6, columnspacing=1.4)
    for ax in axes:
        ax.set_ylabel("Dice, mean of defect classes 1, 3, 4"); ax.tick_params(labelleft=True)
    fig.tight_layout(w_pad=2.0)
    p = st.save_png(fig, "noise_curve", theme); plt.close(fig)
    return p


def fig_miic(theme: str) -> Path:
    """Dumbbell: image AUROC at the native token grid (hollow) and at 64 × 64 (filled), per backbone."""
    plt = _plt(); t = st.use_theme(theme)
    mi = miic_stats()
    bbs = [b for b in st.BACKBONE_LABEL if (b, "knn_frozen") in mi]
    bbs.sort(key=lambda b: mi.get((b, "knn_frozen_tok64"), mi[(b, "knn_frozen")]).mean)
    fig, ax = plt.subplots(figsize=(st.CHART_W, st.CHART_H * 0.95))
    for i, b in enumerate(bbs):
        c = st.backbone_color(b, theme)
        nat = mi[(b, "knn_frozen")]
        den = nat if b == "sam2_hiera_l" else mi.get((b, "knn_frozen_tok64"))
        for m, filled in ((nat, False), (den, True)):
            if m is None:
                continue
            lo, hi = interval(m)
            ax.plot([lo, hi], [i, i], color=c, lw=st.LW_CI * 2.2, alpha=0.45, solid_capstyle="round")
        if den is not None and b != "sam2_hiera_l":
            ax.annotate("", (den.mean, i), (nat.mean, i),
                        arrowprops=dict(arrowstyle="-|>", color=t["muted"], lw=0.9, shrinkA=6, shrinkB=6))
        ax.plot([nat.mean], [i], "o", ms=st.MARKER + 1, mfc=t["surface"], mec=c, mew=2.0, zorder=4)
        if den is not None:
            ax.plot([den.mean], [i], "o", ms=st.MARKER + 1, color=c, mec=t["surface"], mew=1.0, zorder=5)
        right = max(interval(nat)[1], interval(den)[1] if den is not None else 0)
        word = "" if b == "sam2_hiera_l" or den is None else f"  64×64 {compare(den, nat)}"
        ax.text(right + 0.004, i, f"{(den or nat).mean:.3f}{word}", va="center", fontsize=st.FS_NOTE, color=t["ink2"])
    ax.set_yticks(range(len(bbs)), [st.BACKBONE_LABEL[b] for b in bbs])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("MIIC image AUROC (clean protocol, no model is trained)")
    ax.set_xlim(0.77, 1.0)
    ax.set_title("Native token grid (○) vs. the same 64×64 grid for every backbone (●)")
    fig.tight_layout()
    p = st.save_png(fig, "miic_density", theme); plt.close(fig)
    return p


def openworld_stats() -> dict[tuple[str, str], object]:
    """(backbone, eval_set) -> MeanCI of NMI; same rows as the leaderboard (3 edge rows cropped, mean-patch features and
    the row-mean shortcut)."""
    by = defaultdict(list)
    for r in read_csv("openworld.csv"):
        if r["crop_rows"] == "3" and r["feature"] in ("mean_patch", "row_mean"):
            by[(r["backbone"], r["eval_set"])].append(float(r["nmi"]))
    return {k: mean_ci95(v) for k, v in by.items()}


def fig_openworld(theme: str) -> Path:
    """Dumbbell: clustering NMI on all images (hollow) and on the class-balanced subset (filled), per feature."""
    plt = _plt(); t = st.use_theme(theme)
    ow = openworld_stats()
    label = dict(st.BACKBONE_LABEL, row_mean_intensity="row-mean brightness (no model)")
    bbs = [b for b in label if (b, "balanced") in ow and (b, "all") in ow]
    bbs.sort(key=lambda b: ow[(b, "balanced")].mean)
    fig, ax = plt.subplots(figsize=(st.CHART_W, st.CHART_H * 0.95))
    for i, b in enumerate(bbs):
        c = st.backbone_color(b, theme) if b in st.BACKBONE_SLOT else t["muted"]
        a, bal = ow[(b, "all")], ow[(b, "balanced")]
        ax.plot([a.mean, bal.mean], [i, i], color=t["rule"], lw=1.2, zorder=1)
        lo, hi = interval(bal)
        ax.plot([lo, hi], [i, i], color=c, lw=st.LW_CI * 2.2, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.plot([a.mean], [i], "o", ms=st.MARKER + 1, mfc=t["surface"], mec=c, mew=2.0, zorder=4)
        ax.plot([bal.mean], [i], "o", ms=st.MARKER + 1, color=c, mec=t["surface"], mew=1.0, zorder=5)
        ax.text(hi + 0.012, i, f"{bal.mean:.2f}", va="center", fontsize=st.FS_NOTE, color=t["ink2"])
    ax.set_yticks(range(len(bbs)), [label[b] for b in bbs])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("NMI between k-means clusters and the true classes (1 = perfect)")
    ax.set_xlim(0.0, 0.9)
    ax.set_title("All images, 87 % one class (○) vs. at most 100 images per class (●)")
    fig.tight_layout()
    p = st.save_png(fig, "openworld", theme); plt.close(fig)
    return p


def min_snr_stats() -> dict[tuple[str, str], tuple[float, float, float]]:
    """(backbone, adapt) -> (minimum credible SNR9, lo, hi): mean and 95% CI (Student t) over the 3 repeats, the same
    interval as Table 2; setups that do not reach the 90 % mark in every repeat are left out."""
    import make_leaderboard as lbm

    out = {}
    for arm, vals in lbm.min_snr_repeats().items():
        if all(math.isfinite(v) for v in vals):
            m = mean_ci95(vals)
            out[arm] = (m.mean, m.mean - m.ci95, m.mean + m.ci95)
    return out


def fig_noise_tradeoff(theme: str) -> Path:
    """Scatter: clean Dice (y) against the minimum credible SNR9 (x, lower = more noise-tolerant), one point per arm."""
    plt = _plt(); t = st.use_theme(theme)
    ms, nz = min_snr_stats(), noise_stats()
    arms = sorted((a for a in ms if a in nz), key=lambda a: ms[a][0])
    fig, ax = plt.subplots(figsize=(st.CHART_W, st.CHART_H * 1.15))
    for bb, ad in arms:
        c = st.backbone_color(bb, theme); sty = st.ADAPT_STYLE[ad]
        x, lo, hi = ms[(bb, ad)]
        d = nz[(bb, ad)][0][2]                                   # clean cell (lam = inf)
        ax.plot([lo, hi], [d.mean, d.mean], color=c, lw=st.LW_CI * 1.6, alpha=0.55, solid_capstyle="round")
        ax.plot([x, x], [d.mean - d.ci95, d.mean + d.ci95], color=c, lw=st.LW_CI * 1.6, alpha=0.55, solid_capstyle="round")
        ax.plot([x], [d.mean], sty["marker"], ms=st.MARKER + 1.5, color=c, mec=t["surface"], mew=0.9, zorder=4,
                label=st.arm_label(bb, ad))
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("minimum credible SNR9  (←  tolerates more noise)")
    ax.set_ylabel("Dice on clean images  (↑ more accurate)")
    ax.set_title("Noise tolerance against accuracy, one point per setup trained with all labels")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=3, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    p = st.save_png(fig, "noise_tradeoff", theme); plt.close(fig)
    return p


# =========================================================================== pipeline diagram (hand-built SVG)
def pipeline_svg(theme: str) -> Path:
    t = st.THEMES[theme]
    W, H = 990, 430
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{st.SVG_FONT}" role="img" aria-labelledby="ttl desc">',
           '<title id="ttl">SEM-FM-Bench pipeline</title>',
           '<desc id="desc">Four public datasets feed six backbones crossed with five adaptation methods, evaluated on four '
           'tasks; every run writes one CSV row that generates all tables and figures.</desc>',
           f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
           f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["muted"]}"/></marker></defs>']

    def box(x, y, w, h, title, sub="", stroke=None, fill=None, fs=13.5):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill or t["panel"]}" '
                   f'stroke="{stroke or t["rule"]}" stroke-width="1.2"/>')
        ty = y + (h / 2 - 2 if not sub else h / 2 - 6)
        out.append(f'<text x="{x + 14}" y="{ty:.0f}" font-size="{fs}" font-weight="600" fill="{t["ink"]}">{title}</text>')
        if sub:
            out.append(f'<text x="{x + 14}" y="{ty + 18:.0f}" font-size="11.5" fill="{t["ink2"]}">{sub}</text>')

    def head(x, y, text):
        out.append(f'<text x="{x}" y="{y}" font-size="12" font-weight="700" letter-spacing="0.08em" '
                   f'fill="{t["muted"]}">{text}</text>')

    def arrow(x1, y1, x2, y2):
        mx = (x1 + x2) / 2
        out.append(f'<path d="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}" fill="none" stroke="{t["muted"]}" '
                   f'stroke-width="1.3" marker-end="url(#arr)"/>')

    # column 1: data
    head(20, 32, "PUBLIC DATA")
    data = [("Carinthia-S", "4,590 SEM images + expert masks"), ("Carinthia", "4,591 images → in-domain MAE"),
            ("MIIC", "25k IC images, anomaly labels"), ("NIST mds2-3838", "simulated SNR reference scale")]
    ys = [48 + i * 72 for i in range(4)]
    for (a, b), y in zip(data, ys):
        box(20, y, 250, 58, a, b)
    # column 2: models
    mx, mw = 340, 350
    head(mx, 32, "6 BACKBONES × ADAPTATION")
    out.append(f'<rect x="{mx}" y="48" width="{mw}" height="274" rx="11" fill="{t["panel"]}" stroke="{t["rule"]}" '
               f'stroke-width="1.2"/>')
    chips = ["imagenet_vitb16", "dinov2_vitb14", "dinov3_vitb16", "clip_vitb16", "sam2_hiera_l", "mae_carinthia"]
    short = st.BACKBONE_LABEL
    for i, b in enumerate(chips):
        cx, cy = mx + 16 + (i % 2) * 154, 64 + (i // 2) * 40
        c = st.backbone_color(b, theme)
        out.append(f'<rect x="{cx}" y="{cy}" width="144" height="30" rx="15" fill="{t["surface"]}" stroke="{c}" '
                   f'stroke-width="1.6"/>')
        out.append(f'<circle cx="{cx + 16}" cy="{cy + 15}" r="5.5" fill="{c}"/>')
        out.append(f'<text x="{cx + 28}" y="{cy + 19.5}" font-size="12" fill="{t["ink"]}">{short[b]}</text>')
    out.append(f'<text x="{mx + 16}" y="206" font-size="12" fill="{t["ink2"]}">+ ResNet-50 + UPerNet and Sauvola as references'
               '</text>')
    out.append(f'<line x1="{mx + 16}" y1="220" x2="{mx + mw - 16}" y2="220" stroke="{t["rule"]}"/>')
    al = st.ADAPT_LABEL
    rows = [[("frozen " + al["linear_head"], 136), (al["encoder_ft"], 142)],
            [(al["lora"], 50), (al["full_ft"], 122), (al["knn_frozen"] + " (MIIC)", 130)]]
    for r, row in enumerate(rows):
        cx, cy = mx + 16, 234 + r * 40
        for a, w in row:
            dash = ' stroke-dasharray="3 3"' if "kNN" in a else ""
            out.append(f'<rect x="{cx}" y="{cy}" width="{w}" height="30" rx="6" fill="none" stroke="{t["ink2"]}" '
                       f'stroke-width="1"{dash}/>')
            out.append(f'<text x="{cx + 10}" y="{cy + 19.5}" font-size="12" fill="{t["ink"]}">{a}</text>')
            cx += w + 8
    # column 3: tasks
    tx = 750
    head(tx, 32, "4 TASKS")
    tasks = [("Few-shot segmentation", "1 / 4 / 10 / all images per class"), ("Open-world discovery", "leave-one-class-out, NMI"),
             ("Noise robustness", "Dice vs measured SNR"), ("Anomaly detection", "MIIC, image / pixel AUROC")]
    for (a, b), y in zip(tasks, ys):
        box(tx, y, 220, 58, a, b, fs=13)
    for y in ys:
        arrow(270, y + 29, mx - 4, 185)
        arrow(mx + mw, 185, tx - 4, y + 29)
    # bottom band
    out.append(f'<rect x="20" y="350" width="{W - 40}" height="58" rx="9" fill="none" stroke="{t["accent"]}" '
               f'stroke-width="1.3"/>')
    out.append(f'<text x="38" y="374" font-size="13.5" font-weight="600" fill="{t["ink"]}">Every run → one CSV row '
               f'(seed, backbone, adaptation, shot, metrics) → tables, leaderboard and every figure</text>')
    out.append(f'<text x="38" y="394" font-size="11.5" fill="{t["ink2"]}">3 repeats · mean ± 95% CI · “better” only when '
               f'the CIs do not overlap · per-class values next to the average</text>')
    out.append("</svg>")
    p = st.asset("pipeline", theme, "svg")
    p.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return p


# =========================================================================== animations (shared)
def fig_to_image(fig):
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches=None, pad_inches=0, metadata={"Software": None})
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, name: str, theme: str, durations) -> Path:
    p = st.asset(name, theme, "gif")
    pal = [f.quantize(colors=256, method=2, dither=1) for f in frames]   # Floyd-Steinberg: no banding on grey SEM
    pal[0].save(p, save_all=True, append_images=pal[1:], duration=list(durations), loop=0, optimize=True, disposal=1)
    if p.stat().st_size > st.ANIM_MAX_BYTES:
        raise RuntimeError(f"{p.name} is {p.stat().st_size / 1e6:.1f} MB > {st.ANIM_MAX_BYTES / 1e6:.0f} MB")
    return p


def anim_curve(theme: str) -> Path:
    """(c) The fine-tuned shot curve drawn one shot level at a time (1 -> 4 -> 10 -> all)."""
    plt = _plt(); t = st.use_theme(theme)
    seg = seg_stats("iou_macro")
    frames = []
    for k in range(1, len(SHOTS) + 1):
        fig, ax = plt.subplots(figsize=(9.0, 4.3))
        _shot_panel(ax, seg, TUNED_ARMS, t, theme, upto=k, title="", label=True,
                    legend_kw=dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=2.6, labelspacing=0.9))
        ax.set_ylim(0.35, 0.95); ax.set_ylabel(IOU_AXIS)
        fig.suptitle(f"Fine-tuned setups with {['1', '4', '10', 'all'][k - 1]} labelled image{'s' if k > 1 else ''} per class",
                     x=0.02, y=0.975, ha="left", fontsize=st.FS_TITLE, fontweight="bold", color=t["ink"])
        fig.text(0.02, 0.01, "mean ± 95% CI over 3 repeats · results/raw_csv/segmentation.csv", fontsize=st.FS_NOTE,
                 color=t["muted"])
        fig.subplots_adjust(left=0.08, right=0.66, top=0.88, bottom=0.17)
        frames.append(fig_to_image(fig)); plt.close(fig)
    return save_gif(frames, "anim_shot_curve", theme, [st.ANIM_FRAME_MS * 1.4] * (len(frames) - 1) + [st.ANIM_HOLD_MS])


# =========================================================================== CPU inference (qual)
def _qual_modules():
    import make_qual_clip as qc  # noqa: F401  (imports make_qual_figs: sets TORCH_HOME / HF cache, offline)
    import make_qual_figs as q
    import noise_eval as ne

    return q, qc, ne


def _cache_dir() -> Path:
    from semfm_paths import RUNS

    d = RUNS / "readme_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


SELECT_RULE = {"last.pt": "last", "best.pt": "val_best", None: "none"}   # checkpoint -> select_rule in the CSVs


def checkpoint_of(shot: str, adapt: str) -> str | None:
    """The main table's checkpoint rule (train.py, docs/03): 1, 4 and 10 labelled images per class are scored with
    last.pt, all labels ("full") with best.pt, the step that did best on the validation images; zero-shot runs have no
    checkpoint. Decided from the run's config, not from its name: up to 2026-12-12 the test was `"_full_" in run`, which
    also matches full fine-tuning (`full_ft`), so the 4-label runs of the pre-training figure were drawn from best.pt."""
    if adapt == "zero_shot":
        return None
    return "best.pt" if str(shot) == "full" else "last.pt"


def _legacy_checkpoint(run: str) -> str | None:
    """The checkpoint that the rule before 2026-12-12 loaded for `run` (cache files of that time do not record it)."""
    from semfm_paths import RUNS

    ck = "best.pt" if "_full_" in run and "zero_shot" not in run else "last.pt"
    return ck if (RUNS / run / ck).is_file() else None


class Predictor:
    """Loads each run once, predicts on the CPU, caches masks in $RUNS/readme_cache (file: run, image, cell; the
    checkpoint is stored in the file and checked on every read)."""

    def __init__(self):
        self.q, self.qc, self.ne = _qual_modules()
        self.models: dict = {}
        self.cks: dict = {}

    def checkpoint(self, run: str) -> str | None:
        from omegaconf import OmegaConf

        from semfm_paths import RUNS

        if run not in self.cks:
            cfg = OmegaConf.load(RUNS / run / "config.yaml")
            self.cks[run] = checkpoint_of(str(cfg.shot), str(cfg.adapt.name))
        return self.cks[run]

    def _load(self, run: str):
        import torch
        from omegaconf import OmegaConf

        import train
        from semfm_paths import RUNS

        if run in self.models:
            return self.models[run]
        d = RUNS / run
        cfg = OmegaConf.load(d / "config.yaml")
        cfg.pretrained = True
        if train.variant_of(cfg):
            raise ValueError(f"{run}: variant {train.variant_of(cfg)!r}, expected the main setting")
        model = train.build_model(cfg)[0]
        ck = self.checkpoint(run)
        if ck is not None:
            if not (d / ck).is_file():
                raise FileNotFoundError(d / ck)
            train.load_state(model, d / ck, torch.device("cpu"))
        self.models = {run: (model.eval(), int(cfg.backbone.pad_multiple))}   # keep one model in memory
        return self.models[run]

    def __call__(self, run: str, image_id: str, img: np.ndarray, cell: str = "clean") -> np.ndarray:
        ck = self.checkpoint(run)
        f = _cache_dir() / f"{run}__{image_id}__{cell}.npz"
        if f.is_file():
            with np.load(f) as z:
                made_with = str(z["ck"]) if "ck" in z.files else str(_legacy_checkpoint(run))
                if made_with == str(ck):
                    return np.unpackbits(z["m"])[: z["n"]].reshape(z["shape"]).astype(bool)
            stale = f.parent / "stale" / f.name                # kept, not overwritten: masks from another checkpoint
            stale.parent.mkdir(exist_ok=True)
            f.replace(stale)
            print(f"  cache {f.name} was made with {made_with}, expected {ck}: moved to {stale.parent.name}/", flush=True)
        model, pm = self._load(run)
        m = self.ne.predict_batch(model, pm, [img], "cpu")[0]
        np.savez_compressed(f, m=np.packbits(m.ravel()), n=m.size, shape=np.array(m.shape), ck=np.array(str(ck)))
        print(f"  predicted {run} {image_id[:8]} {cell} ({ck})", flush=True)
        return m


def _overlay(ax, img, pred=None, gt=None, t=None):
    from skimage.measure import find_contours

    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    if pred is not None and pred.any():
        rgba = np.zeros((*pred.shape, 4))
        rgba[pred] = (*[int(st.PRED_COLOR[i:i + 2], 16) / 255 for i in (1, 3, 5)], st.PRED_ALPHA)
        ax.imshow(rgba, interpolation="nearest")
    if gt is not None and gt.any():
        for cnt in find_contours(gt.astype(float), 0.5):
            ax.plot(cnt[:, 1], cnt[:, 0], color=st.GT_COLOR, lw=1.3)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _tag(ax, text, t):
    ax.text(0.03, 0.04, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=st.FS_NOTE + 0.5,
            color="#ffffff", fontweight="bold", bbox=dict(boxstyle="round,pad=0.28", fc="#000000", ec="none", alpha=0.62))


def _legend_strip(fig, t, y=0.015):
    fig.text(0.02, y, "■", color=st.PRED_COLOR, fontsize=10, va="bottom")
    fig.text(0.04, y, "model prediction", color=t["ink2"], fontsize=st.FS_NOTE, va="bottom")
    fig.text(0.20, y, "—", color=st.GT_COLOR, fontsize=10, va="bottom", fontweight="bold")
    fig.text(0.225, y, "expert mask outline", color=t["ink2"], fontsize=st.FS_NOTE, va="bottom")
    fig.text(0.98, y, "Carinthia-S (Kofler & Hasić, CC BY 4.0)", color=t["muted"], fontsize=st.FS_NOTE - 0.5,
             va="bottom", ha="right")


HERO_CLASSES = ("1", "3", "4")      # the three main macro classes


def qual_inputs(P: Predictor):
    from carinthia import load_index, load_pair

    index = load_index()
    picked = P.q.select_images(index)
    items = [picked[c] for c in HERO_CLASSES]
    pairs = {it.image_id: load_pair(it) for it in items}
    return index, items, pairs


def _iou(pred, gt):
    import eval as ev

    return float(ev.iou(pred, gt))


def _check(run, image_id, value, key="iou", tol=0.02, noise_row=None):
    """Cross-check a recomputed per-image metric against the GPU per-image CSV; prints, never hides, a difference."""
    if noise_row is not None:
        ref = float(noise_row[key])
    else:
        ref = float(_per_image(run)[image_id][key])
    flag = "" if abs(value - ref) <= tol else "  <-- differs"
    print(f"    check {run} {image_id[:8]}: CPU {key} {value:.3f} vs CSV {ref:.3f}{flag}")
    return abs(value - ref)


_PER: dict = {}


def _per_image(run):
    if run not in _PER:
        with open(RAW / "per_image" / f"{run}.csv", newline="", encoding="utf-8") as f:
            _PER[run] = {r["image"]: r for r in csv.DictReader(f)}
    return _PER[run]


ZS_RUN, FT1_RUN = "sam2_hiera_l_zero_shot_full_s0", "sam2_hiera_l_encoder_ft_1_s0_ss0"


def fig_hero(P, items, pairs, theme: str) -> Path:
    plt = _plt(); t = st.use_theme(theme)
    seg = seg_stats("iou_macro")
    fig, axes = plt.subplots(2, len(items), figsize=(3.05 * len(items), 6.75))
    rows = ((ZS_RUN, "SAM2 off the shelf", seg[("sam2_hiera_l", "zero_shot")]["full"]),
            (FT1_RUN, "SAM2 + 1 labelled image per class", seg[("sam2_hiera_l", "encoder_ft")]["1"]))
    for i, (run, title, agg) in enumerate(rows):
        for j, it in enumerate(items):
            img, gt = pairs[it.image_id]
            pred = P(run, it.image_id, img)
            v = _iou(pred, gt)
            _check(run, it.image_id, v)
            _overlay(axes[i, j], img, pred, gt, t)
            _tag(axes[i, j], f"IoU {v:.2f}", t)
        axes[i, 0].text(-0.04, 0.5, f"{title}\nmean IoU {agg.mean:.2f} ± {agg.ci95:.2f}", transform=axes[i, 0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=st.FS_LABEL, color=t["ink"], fontweight="bold")
    for j, it in enumerate(items):
        axes[0, j].set_title(f"defect class {it.cls}", fontsize=st.FS_LABEL, color=t["ink2"], loc="center",
                             fontweight="normal", pad=6)
    _legend_strip(fig, t)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.955, bottom=0.05, wspace=0.03, hspace=0.06)
    p = st.save_png(fig, "hero", theme); plt.close(fig)
    return p


SHOT_RUNS = [(ZS_RUN, "off the shelf (0 labels)", ("sam2_hiera_l", "zero_shot", "full")),
             ("sam2_hiera_l_encoder_ft_1_s0_ss0", "1 labelled image per class", ("sam2_hiera_l", "encoder_ft", "1")),
             ("sam2_hiera_l_encoder_ft_4_s0_ss0", "4 labelled images per class", ("sam2_hiera_l", "encoder_ft", "4")),
             ("sam2_hiera_l_encoder_ft_10_s0_ss0", "10 labelled images per class", ("sam2_hiera_l", "encoder_ft", "10")),
             ("sam2_hiera_l_encoder_ft_full_s0", "all {n_train:,} training images", ("sam2_hiera_l", "encoder_ft", "full"))]


def anim_shots(P, items, pairs, theme: str) -> Path:
    """(b) SAM2 encoder fine-tuning: 0 -> 1 -> 4 -> 10 -> all labelled images, same three test images."""
    plt = _plt(); t = st.use_theme(theme)
    seg = seg_stats("iou_macro")
    import json

    n_train = len(json.loads((REPO / "data" / "splits" / "A_seed0.json").read_text(encoding="utf-8"))["train"])
    frames = []
    for k, (run, title, (bb, ad, shot)) in enumerate(SHOT_RUNS):
        title = title.format(n_train=n_train)
        fig = plt.figure(figsize=(9.6, 4.6))
        gs = fig.add_gridspec(1, len(items), left=0.01, right=0.72, top=0.88, bottom=0.1, wspace=0.04)
        for j, it in enumerate(items):
            ax = fig.add_subplot(gs[0, j])
            img, gt = pairs[it.image_id]
            pred = P(run, it.image_id, img)
            v = _iou(pred, gt)
            _check(run, it.image_id, v)
            _overlay(ax, img, pred, gt, t)
            _tag(ax, f"IoU {v:.2f}", t)
        ax = fig.add_axes((0.80, 0.16, 0.18, 0.66))
        ms = [seg[(b, a)][s] for _, _, (b, a, s) in SHOT_RUNS]
        c = st.backbone_color("sam2_hiera_l", theme)
        ys = np.arange(len(ms))[::-1]
        for i, (m, y) in enumerate(zip(ms, ys)):
            on = i <= k                      # later shot levels stay empty (no spoiler)
            if on:
                ax.barh(y, m.mean, height=0.62, color=c, alpha=1.0 if i == k else 0.5)
                ax.errorbar(m.mean, y, xerr=m.ci95, color=t["ink2"], lw=1, capsize=0)
                ax.text(m.mean + m.ci95 + 0.02, y, f"{m.mean:.2f}", va="center", fontsize=st.FS_NOTE, color=t["ink"])
        ax.set_yticks(ys, ["0", "1", "4", "10", "all"]); ax.set_ylim(-0.6, len(ms) - 0.4)
        ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.5, 1.0])
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        ax.set_title("mean IoU, 3 repeats", fontsize=st.FS_NOTE + 0.5, loc="left", fontweight="bold", pad=4)
        ax.set_ylabel("labels per class", fontsize=st.FS_NOTE); ax.set_xlabel(IOU_AXIS.replace(", mean", "," + chr(10) + "mean"), fontsize=st.FS_NOTE)
        fig.suptitle(f"SAM2 encoder fine-tuning · {title}", x=0.02, ha="left", fontsize=st.FS_TITLE, fontweight="bold",
                     color=t["ink"])
        _legend_strip(fig, t)
        frames.append(fig_to_image(fig)); plt.close(fig)
    return save_gif(frames, "anim_shots", theme, [st.ANIM_FRAME_MS * 1.6] * (len(frames) - 1) + [st.ANIM_HOLD_MS])


NOISE_ANIM_CLASS = "4"


def noise_anim_arms(nz) -> list[tuple[str, str]]:
    """Fixed rule: among the full-shot ViT / SAM2 arms (ResNet-50 excluded: legacy checkpoint format), the arm with the
    highest clean test-set Dice and the arm with the lowest test-set Dice at the strongest noise (contrast 100)."""
    arms = [a for a in nz if a[0] != "resnet50"]
    best = max(arms, key=lambda a: nz[a][0][2].mean)
    worst = min((a for a in arms if a != best), key=lambda a: nz[a][-1][2].mean)
    return [best, worst]


def anim_noise(P, index, theme: str) -> Path:
    """(a) One split-C test image under increasing Poisson noise (contrast 100), two full-shot arms (seed 0)."""
    from carinthia import load_pair

    from degrade import nist_grid as ng

    plt = _plt(); t = st.use_theme(theme)
    it = P.q.select_images(index)[NOISE_ANIM_CLASS]
    img0, gt = load_pair(it)
    nz = noise_stats()
    NOISE_ANIM_ARMS = noise_anim_arms(nz)
    lams = [p[0] for p in nz[NOISE_ANIM_ARMS[0]]]
    per = _noise_rows(it.image_id)
    frames = []
    for k, lam in enumerate(lams):
        img, info = ng.degrade(img0, gt, it.image_id, None if math.isinf(lam) else lam, 100)
        cell = "clean" if math.isinf(lam) else f"lam{lam:g}_c100"
        fig = plt.figure(figsize=(9.6, 4.9))
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.05)
        ax = fig.add_subplot(gs[0, 0]); _overlay(ax, img, None, gt, t)
        ax.set_title("input", fontsize=st.FS_LABEL, color=t["ink2"], fontweight="normal", loc="center")
        _tag(ax, f"SNR9 {info['snr9']:.2f}", t)
        for j, (bb, ad) in enumerate(NOISE_ANIM_ARMS):
            run = f"{bb}_{ad}_full_s0"
            pred = P(run, it.image_id, img, cell)
            import eval as ev

            d = float(ev.dice(pred, gt))
            row = per.get((f"{bb}/{ad}", "inf" if math.isinf(lam) else str(float(lam))))
            if row is not None:
                _check(run, it.image_id, d, key="dice", noise_row=row)
            ax = fig.add_subplot(gs[0, 1 + j]); _overlay(ax, img, pred, gt, t)
            ax.set_title(st.arm_label(bb, ad).replace(", ", chr(10)), fontsize=st.FS_LABEL, color=t["ink2"], fontweight="normal",
                         loc="center")
            _tag(ax, f"Dice {d:.2f}", t)
        ax = fig.add_subplot(gs[0, 3])
        for bb, ad in NOISE_ANIM_ARMS:
            pts = nz[(bb, ad)]; c = st.backbone_color(bb, theme)
            x = [p[1] for p in pts]; m = np.array([p[2].mean for p in pts]); h = np.array([p[2].ci95 for p in pts])
            ax.fill_between(x, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=c, alpha=st.CI_ALPHA, lw=0)
            ax.plot(x, m, color=c, lw=st.LW_DATA * 0.9, ls=st.ADAPT_STYLE[ad]["ls"])
            ax.plot([x[k]], [m[k]], "o", color=c, ms=st.MARKER + 1, mec=t["surface"], mew=1.2, zorder=5)
        ax.axvline(nz[NOISE_ANIM_ARMS[0]][k][1], color=t["muted"], lw=0.8, ls=":")
        ax.set_ylim(0, 1); ax.yaxis.tick_right(); ax.yaxis.set_label_position("right")
        ax.set_xlabel("SNR9 (test-set median)", fontsize=st.FS_NOTE); ax.set_ylabel("Dice, whole test set", fontsize=st.FS_NOTE)
        ax.tick_params(labelsize=st.FS_NOTE - 0.5)
        noise = "clean" if math.isinf(lam) else f"Poisson λ = {lam:g}"
        fig.suptitle(f"Noise robustness · {noise}", x=0.02, ha="left", fontsize=st.FS_TITLE, fontweight="bold",
                     color=t["ink"])
        _legend_strip(fig, t)
        fig.subplots_adjust(left=0.01, right=0.93, top=0.86, bottom=0.12)
        frames.append(fig_to_image(fig)); plt.close(fig)
    return save_gif(frames, "anim_noise", theme, [st.ANIM_FRAME_MS] * (len(frames) - 1) + [st.ANIM_HOLD_MS])


def _noise_rows(image_id: str) -> dict:
    from semfm_paths import RUNS

    out = {}
    with open(RUNS / "noise" / "seed0_per_image.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["image"] == image_id and r["contrast"] == "100":
                out[(r["arm"], r["lam"])] = r
    return out


FAIL_SAM2 = "sam2_hiera_l_encoder_ft_1_s1_ss1"
FAIL_CLIP = "clip_vitb16_linear_head_10_s0_ss0"


def fig_failures(P, index, theme: str) -> Path:
    """Two failure modes on defect-free images (fixed selection rules of make_qual_figs / make_qual_clip)."""
    from carinthia import load_pair, load_split_items

    plt = _plt(); t = st.use_theme(theme)
    clean1 = sorted((it for it in load_split_items("A_seed1.json", "test", index) if it.cls == P.q.CLEAN),
                    key=lambda it: it.image_id)[0]
    clip_item = P.qc.pick_clean(index)[0]
    cases = [(FAIL_SAM2, clean1, "SAM2, encoder fine-tuning, 1 labelled image per class (repeat 2)", "stripe on the top edge"),
             (FAIL_CLIP, clip_item, "CLIP, linear head, 10 labelled images per class", "blob at the right edge")]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.5), gridspec_kw=dict(width_ratios=[1, 0.62, 1, 0.62], wspace=0.06))
    for j, (run, it, title, what) in enumerate(cases):
        img, _ = load_pair(it)
        pred = P(run, it.image_id, img)
        n = int(pred.sum())
        _check(run, it.image_id, float(n), key="pred_area", tol=max(50, 0.05 * n))
        ax, az = axes[2 * j], axes[2 * j + 1]
        _overlay(ax, img, pred, None, t)
        _tag(ax, f"false alarm {n:,} px", t)
        ax.set_title(title, fontsize=st.FS_NOTE + 0.5, color=t["ink"], loc="left", fontweight="bold", pad=4)
        ys, xs = np.nonzero(pred)
        if n:
            cy, cx = int(np.median(ys)), int(np.median(xs))
        else:
            cy, cx = img.shape[0] // 2, img.shape[1] // 2
        r = 40
        y0, x0 = max(0, min(cy - r, img.shape[0] - 2 * r)), max(0, min(cx - r, img.shape[1] - 2 * r))
        _overlay(az, img[y0:y0 + 2 * r, x0:x0 + 2 * r], pred[y0:y0 + 2 * r, x0:x0 + 2 * r], None, t)
        az.set_title(f"enlarged: {what}", fontsize=st.FS_NOTE, color=t["ink2"], loc="left", fontweight="normal", pad=4)
        from matplotlib.patches import Rectangle

        ax.add_patch(Rectangle((x0, y0), 2 * r, 2 * r, fill=False, ec=t["accent"], lw=1.2))
        for sp in az.spines.values():
            sp.set_visible(True); sp.set_color(t["accent"]); sp.set_linewidth(1.2)
    fig.text(0.0, 0.0, "Both images are defect-free (class 6): any orange pixel is a false alarm. "
             "Carinthia-S (Kofler & Hasić, CC BY 4.0).", fontsize=st.FS_NOTE, color=t["muted"])
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.07)
    p = st.save_png(fig, "failures", theme); plt.close(fig)
    return p


CREDIT_CS = "Carinthia-S (Kofler & Hasić, CC BY 4.0)"


def fig_classes(P, index, theme: str) -> Path:
    """One test image per class (fixed rule of make_qual_figs.select_images) with the expert outline and the class size."""
    from carinthia import load_pair

    plt = _plt(); t = st.use_theme(theme)
    picked = P.q.select_images(index)
    counts = defaultdict(int)
    for it in index.values():
        counts[it.cls] += 1
    total = sum(counts.values())
    classes = [c for c in P.q.CLASSES if c in picked]
    fig, axes = plt.subplots(1, len(classes), figsize=(1.83 * len(classes), 2.55))
    for ax, c in zip(axes, classes):
        img, gt = load_pair(picked[c])
        _overlay(ax, img, None, gt, t)
        ax.set_title(f"class {c}" + (" (no defect)" if c == P.q.CLEAN else ""), fontsize=st.FS_LABEL, color=t["ink"],
                     loc="center", fontweight="bold", pad=5)
        share = 100 * counts[c] / total
        _tag(ax, f"{counts[c]:,} images ({share:.0f}%)" if share >= 1 else f"{counts[c]:,} images (<1%)", t)
    fig.text(0.02, 0.015, "—", color=st.GT_COLOR, fontsize=10, va="bottom", fontweight="bold")
    fig.text(0.04, 0.015, "expert mask outline", color=t["ink2"], fontsize=st.FS_NOTE, va="bottom")
    fig.text(0.98, 0.015, CREDIT_CS, color=t["muted"], fontsize=st.FS_NOTE - 0.5, va="bottom", ha="right")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.09, wspace=0.04)
    p = st.save_png(fig, "classes", theme); plt.close(fig)
    return p


PRETRAIN_RUNS = [("imagenet_vitb16_full_ft_4_s0_ss0", "ViT (ImageNet) start", ("imagenet_vitb16", "full_ft")),
                 ("mae_carinthia_full_ft_4_s0_ss0", "MAE (Carinthia) start", ("mae_carinthia", "full_ft"))]


def fig_pretrain(P, items, pairs, theme: str) -> Path:
    """Q2: the same ViT-B/16, fully fine-tuned on 4 labelled images per class from two starting points (seed 0)."""
    plt = _plt(); t = st.use_theme(theme)
    seg = seg_stats("iou_macro")
    fig, axes = plt.subplots(2, len(items), figsize=(3.05 * len(items), 6.75))
    for i, (run, title, arm) in enumerate(PRETRAIN_RUNS):
        agg = seg[arm]["4"]
        for j, it in enumerate(items):
            img, gt = pairs[it.image_id]
            pred = P(run, it.image_id, img)
            v = _iou(pred, gt)
            if (RAW / "per_image" / f"{run}.csv").is_file():
                _check(run, it.image_id, v)
            _overlay(axes[i, j], img, pred, gt, t)
            _tag(axes[i, j], f"IoU {v:.2f}", t)
        axes[i, 0].text(-0.04, 0.5, f"{title}, 4 labels per class\nmean IoU {agg.mean:.2f} ± {agg.ci95:.2f}",
                        transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=st.FS_LABEL,
                        color=t["ink"], fontweight="bold")
    for j, it in enumerate(items):
        axes[0, j].set_title(f"defect class {it.cls}", fontsize=st.FS_LABEL, color=t["ink2"], loc="center",
                             fontweight="normal", pad=6)
    _legend_strip(fig, t)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.955, bottom=0.05, wspace=0.03, hspace=0.06)
    p = st.save_png(fig, "pretrain", theme); plt.close(fig)
    return p


NOISE_STRIP_LAMS = (math.inf, 250.0, 60.0, 15.0, 7.0)


def fig_noise_strip(P, index, theme: str) -> Path:
    """Q4, static: the image of the noise animation at five noise levels; input and the two arms of the animation."""
    from carinthia import load_pair

    import eval as ev
    from degrade import nist_grid as ng

    plt = _plt(); t = st.use_theme(theme)
    it = P.q.select_images(index)[NOISE_ANIM_CLASS]
    img0, gt = load_pair(it)
    arms = noise_anim_arms(noise_stats())
    per = _noise_rows(it.image_id)
    rows = [None] + arms
    fig, axes = plt.subplots(len(rows), len(NOISE_STRIP_LAMS), figsize=(1.62 * len(NOISE_STRIP_LAMS), 1.66 * len(rows) + 0.5))
    for j, lam in enumerate(NOISE_STRIP_LAMS):
        img, info = ng.degrade(img0, gt, it.image_id, None if math.isinf(lam) else lam, 100)
        cell = "clean" if math.isinf(lam) else f"lam{lam:g}_c100"
        for i, arm in enumerate(rows):
            ax = axes[i, j]
            if arm is None:
                _overlay(ax, img, None, gt, t)
                _tag(ax, f"SNR9 {info['snr9']:.2f}", t)
                ax.set_title("original image" if math.isinf(lam) else f"Poisson λ = {lam:g}", fontsize=st.FS_LABEL,
                             color=t["ink"], loc="center", fontweight="bold", pad=5)
                continue
            bb, ad = arm
            run = f"{bb}_{ad}_full_s0"
            pred = P(run, it.image_id, img, cell)
            d = float(ev.dice(pred, gt))
            row = per.get((f"{bb}/{ad}", "inf" if math.isinf(lam) else str(float(lam))))
            if row is not None:
                _check(run, it.image_id, d, key="dice", noise_row=row)
            _overlay(ax, img, pred, gt, t)
            _tag(ax, f"Dice {d:.2f}", t)
    for i, arm in enumerate(rows):
        axes[i, 0].text(-0.04, 0.5, "input" if arm is None else st.arm_label(*arm).replace(", ", "\n"),
                        transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=st.FS_NOTE + 0.5,
                        color=t["ink"], fontweight="bold")
    fig.text(0.5, 0.965, "less noise  ←                                                    →  more noise", ha="center",
             va="bottom", fontsize=st.FS_NOTE, color=t["ink2"])
    _legend_strip(fig, t)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.925, bottom=0.05, wspace=0.03, hspace=0.04)
    p = st.save_png(fig, "noise_strip", theme); plt.close(fig)
    return p


MIIC_BACKBONE = "dinov2_vitb14"
CREDIT_MIIC = ("MIIC (D. Cheng, DR-NTU; Huang et al., ICIP 2021), CC BY-NC 4.0: non-commercial use only. Green outline: expert "
               "mask. Anomaly maps (same colour scale) added.")


def miic_examples():
    """One normal and one anomalous MIIC test image with their anomaly maps (frozen DINOv2 features, clean protocol,
    bank seed 0, as in the benchmark). Fixed rule: in each group, the image whose score is the group median.
    Cached in $RUNS/readme_cache/miic_examples.npz (needs the MIIC dataset and takes GPU minutes the first time)."""
    f = _cache_dir() / "miic_examples.npz"
    if f.is_file():
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}
    import torch

    import anomaly_miic as am
    from backbones.frozen import load_frozen

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tests, labels, masks = am.test_set()
    model, p = load_frozen(MIIC_BACKBONE, device)
    with torch.no_grad():
        test_f = am.patch_features(model, p, tests, device)
        pool = am.bank_pool("clean")
        rng = np.random.default_rng(0)
        bank = [pool[i] for i in sorted(rng.choice(len(pool), size=min(am.BANK_IMAGES, len(pool)), replace=False))]
        bank_f = am.patch_features(model, p, bank, device)
        scores, pix = am.maps_to_scores(am.score_maps(test_f, bank_f), p)
    out = dict(auroc=np.array(am.auroc(scores, labels)), vmin=np.array(float(np.percentile(pix[labels == 0], 50))),
               vmax=np.array(float(np.percentile(pix[labels == 1], 99.9))))
    for name, lab in (("normal", 0), ("abnormal", 1)):
        idx = np.flatnonzero(labels == lab)
        k = idx[np.argsort(scores[idx], kind="stable")[(len(idx) - 1) // 2]]
        out[f"{name}_img"] = am.load_grey(tests[k])
        out[f"{name}_map"] = pix[k]
        out[f"{name}_mask"] = am.load_mask(masks[k])
        out[f"{name}_score"] = np.array(float(scores[k]))
        out[f"{name}_name"] = np.array(tests[k].name)
    np.savez_compressed(f, **out)
    print(f"  MIIC examples: {out['normal_name']} / {out['abnormal_name']}, image AUROC {float(out['auroc']):.4f}", flush=True)
    return out


def fig_miic_examples(theme: str) -> Path:
    from skimage.measure import find_contours

    plt = _plt(); t = st.use_theme(theme)
    z = miic_examples()
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.25))
    vmin, vmax = float(z["vmin"]), float(z["vmax"])
    for j, name in enumerate(("normal", "abnormal")):
        img, amap, mask = z[f"{name}_img"], z[f"{name}_map"], z[f"{name}_mask"]
        ax, am_ax = axes[2 * j], axes[2 * j + 1]
        _overlay(ax, img, None, None, t)
        for cnt in find_contours(mask.astype(float), 0.5):
            ax.plot(cnt[:, 1], cnt[:, 0], color=st.GT_COLOR, lw=1.3)
        ax.set_title("normal test image" if name == "normal" else "anomalous test image",
                     fontsize=st.FS_NOTE + 0.5, color=t["ink"], loc="left", fontweight="bold", pad=4)
        am_ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(0, 1, 0, 1))
        h = am_ax.imshow(amap, cmap="magma", vmin=vmin, vmax=vmax, alpha=0.78, extent=(0, 1, 0, 1), interpolation="bilinear")
        am_ax.set_xticks([]); am_ax.set_yticks([]); am_ax.grid(False)
        for sp in am_ax.spines.values():
            sp.set_visible(False)
        am_ax.set_title("its anomaly map", fontsize=st.FS_NOTE, color=t["ink2"], loc="left",
                        fontweight="normal", pad=4)
        _tag(am_ax, f"image score {float(z[f'{name}_score']):.2f}", t)
    cax = fig.add_axes((0.928, 0.2, 0.012, 0.6))
    cb = fig.colorbar(h, cax=cax)
    cb.set_label("distance to the nearest normal patch", fontsize=st.FS_NOTE, color=t["ink2"])
    cb.ax.tick_params(labelsize=st.FS_NOTE - 0.5, colors=t["ink2"]); cb.outline.set_visible(False)
    fig.text(0.0, 0.0, CREDIT_MIIC, fontsize=st.FS_NOTE, color=t["muted"])
    fig.subplots_adjust(left=0.005, right=0.915, top=0.9, bottom=0.08, wspace=0.05)
    p = st.save_png(fig, "miic_examples", theme); plt.close(fig)
    return p


# =========================================================================== main
def charts() -> list[Path]:
    out = []
    for th in THEMES:
        out += [pipeline_svg(th), fig_shot_curve(th), fig_noise(th), fig_noise_tradeoff(th), fig_openworld(th),
                fig_miic(th), anim_curve(th)]
    write_headline()
    return out


def qual() -> list[Path]:
    import torch

    torch.set_num_threads(8)
    P = Predictor()
    index, items, pairs = qual_inputs(P)
    out = []
    for th in THEMES:
        out += [fig_hero(P, items, pairs, th), anim_shots(P, items, pairs, th), anim_noise(P, index, th),
                fig_failures(P, index, th), fig_classes(P, index, th), fig_pretrain(P, items, pairs, th),
                fig_noise_strip(P, index, th), fig_miic_examples(th)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=["charts", "qual", "all"], default="charts")
    ap.add_argument("--check", action="store_true", help="only check that the README headline block is up to date")
    a = ap.parse_args(argv)
    if a.check:
        ok = write_headline(check=True)
        print("README headline block", "up to date" if ok else "STALE: run python scripts/make_readme_figs.py charts")
        return 0 if ok else 1
    paths = (charts() if a.what in ("charts", "all") else []) + (qual() if a.what in ("qual", "all") else [])
    for p in paths:
        print(f"wrote {p.relative_to(REPO)} ({p.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
