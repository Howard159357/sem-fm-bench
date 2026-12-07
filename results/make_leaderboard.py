"""results/make_leaderboard.py — result tables, generated from results/raw_csv/*.csv. Never hand-edit.

    python results/make_leaderboard.py           # writes results/leaderboard.md and the table blocks of the docs/ pages
    python results/make_leaderboard.py --check   # exit 1 if any of them is stale

The docs/ pages (one per question) carry the table that belongs to them between <!-- TABLES:BEGIN/END --> markers,
docs/09_benchmark_design.md the published reference numbers and docs/11_data_and_licences.md the reference list.

Four tables, all mean ± 95% CI half-width (Student t over seeds 0-2) unless stated:
  1. segmentation (Carinthia-S split A): IoU macro (classes 1/3/4) per shot, Dice macro and fpr_clean at full shot;
  2. noise robustness (split C): minimum credible SNR9 with its bootstrap 95% CI, NEXT TO the clean Dice
     (a frozen linear head tolerates more noise but starts lower, so both are always shown);
  3. open-world discovery (split B): NMI, frozen mean-patch features, k-means with k_true (all images / balanced);
  4. MIIC anomaly detection, clean protocol: image / pixel AUROC.
In every column the best arm and every arm whose 95% CI overlaps the best one are marked ★ (CI overlap rule: an arm is only
called better where the CIs do not overlap). Variants (ld0.65, SAM2 ablations / prompt variants) are excluded here; they
stay in results/tables.md.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from eval import mean_ci95  # noqa: E402

RAW = HERE / "raw_csv"
OUT = HERE / "leaderboard.md"
README = REPO / "README.md"
BEGIN, END = "<!-- LEADERBOARD:BEGIN -->", "<!-- LEADERBOARD:END -->"
MAIN_SEEDS = {0, 1, 2}
SHOTS = ("1", "4", "10", "full")

# One name per model and per method on every public page (docs/02_models_and_terms.md explains them).
_MODEL = {"sauvola": "Sauvola", "resnet50": "ResNet-50 + UPerNet", "sam2_hiera_l": "SAM2", "imagenet_vitb16": "ViT (ImageNet)",
          "dinov2_vitb14": "DINOv2", "dinov3_vitb16": "DINOv3", "clip_vitb16": "CLIP", "mae_carinthia": "MAE (Carinthia)",
          "row_mean_intensity": "row-mean brightness (no model)"}
_METHOD = {"none": "classical, no training", "zero_shot": "zero-shot", "linear_head": "linear head", "lora": "LoRA",
           "encoder_ft": "encoder fine-tuning", "full_ft": "full fine-tuning"}
_ARMS = [("sauvola", "none"), ("resnet50", "full_ft"), ("sam2_hiera_l", "zero_shot"), ("sam2_hiera_l", "encoder_ft"),
         ("sam2_hiera_l", "lora"), ("imagenet_vitb16", "linear_head"), ("imagenet_vitb16", "lora"),
         ("imagenet_vitb16", "full_ft"), ("dinov2_vitb14", "linear_head"), ("dinov2_vitb14", "lora"),
         ("dinov3_vitb16", "linear_head"), ("dinov3_vitb16", "lora"), ("clip_vitb16", "linear_head"),
         ("mae_carinthia", "full_ft")]
_BACKBONES = ["imagenet_vitb16", "dinov2_vitb14", "dinov3_vitb16", "clip_vitb16", "mae_carinthia", "sam2_hiera_l",
              "row_mean_intensity"]
ARM_NAME = {a: f"{_MODEL[a[0]]}, {_METHOD[a[1]]}" if a[1] != "none" else f"{_MODEL[a[0]]} (classical, no training)" for a in _ARMS}
BACKBONE_NAME = {b: _MODEL[b] for b in _BACKBONES}


def arm_name(a) -> str:
    return ARM_NAME.get(a, "/".join(a))


def arm_prose(a) -> str:
    """The name of a setup inside a sentence: 'DINOv3 with LoRA', 'the DINOv2 linear head' (tables: 'DINOv3, LoRA')."""
    b, ad = a
    return f"the {_MODEL[b]} linear head" if ad == "linear_head" else f"{_MODEL[b]} with {_METHOD[ad]}"


def backbone_name(b) -> str:
    return BACKBONE_NAME.get(b, b)


def _read(name: str) -> list[dict]:
    p = RAW / name
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Cell:
    """mean, 95% CI interval (lo, hi) and the printed text of one table cell."""

    def __init__(self, mean=math.nan, lo=math.nan, hi=math.nan, text="–", higher_better=True):
        self.mean, self.lo, self.hi, self.text, self.hb = mean, lo, hi, text, higher_better


def ci_cell(vals: list[float], higher_better: bool = True, digits: int = 3) -> Cell:
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return Cell()
    m = mean_ci95(vals)
    h = m.ci95 if len(vals) > 1 and math.isfinite(m.ci95) else math.nan
    text = f"{m.mean:.{digits}f}" + (f" ± {h:.{digits}f}" if math.isfinite(h) else " (n=1)")
    return Cell(m.mean, m.mean - (h if math.isfinite(h) else 0), m.mean + (h if math.isfinite(h) else 0), text, higher_better)


def star_columns(rows: list[list[Cell]]) -> None:
    """Mark ★ on the best cell of each column and on every cell whose interval overlaps the best one."""
    for j in range(len(rows[0]) if rows else 0):
        col = [r[j] for r in rows if math.isfinite(r[j].mean)]
        if len(col) < 2:
            continue
        best = max(col, key=lambda c: c.mean) if col[0].hb else min(col, key=lambda c: c.mean)
        for c in col:
            if c.lo <= best.hi and best.lo <= c.hi:
                c.text = f"★ {c.text}"


def md_table(header: list[str], labels: list[str], rows: list[list[Cell]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join([lab] + [c.text for c in r]) + " |" for lab, r in zip(labels, rows)]
    return "\n".join(out) + "\n"


def segmentation_table(fmt=None, compact: bool = False, part: str | None = None) -> str:
    """compact (question 3 page): IoU at 1 image and with all labels plus the false-alarm rate at every label amount;
    otherwise every column. part narrows the table so that it fits a phone screen: 'labels' (IoU at 1, 4, 10, all) or
    'all' (IoU, Dice and false alarms with all labels); with compact, 'alarms' (false alarms at 1, 4, 10, all) or 'iou'
    (IoU at 1 and all). Stars are set per column, so a part carries the same stars as the full table."""
    rows = [r for r in _read("segmentation.csv") if int(r["seed"]) in MAIN_SEEDS and not r.get("variant", "")]
    by = defaultdict(list)
    for r in rows:
        by[(r["backbone"], r["adapt"], str(r["shot"]))].append(r)
    arms = [a for a in ARM_NAME if any(k[:2] == a for k in by)]
    f = lambda rs, k: [float(r[k]) for r in rs if r.get(k, "") != ""]   # noqa: E731
    if compact:
        table = [[ci_cell(f(by.get((*a, "1"), []), "iou_macro")), ci_cell(f(by.get((*a, "full"), []), "iou_macro"))]
                 + [ci_cell(f(by.get((*a, s), []), "fpr_clean"), higher_better=False) for s in SHOTS] for a in arms]
        star_columns(table)
        header = ["setup", "IoU, 1 image per class", "IoU, all labels", "false alarms, 1 image ↓", "false alarms, 4 ↓",
                  "false alarms, 10 ↓", "false alarms, all labels ↓"]
        if part == "alarms":
            keep, header = [2, 3, 4, 5], ["setup", "1 image per class ↓", "4 ↓", "10 ↓", "all labels ↓"]
        elif part == "iou":
            keep, header = [0, 1], ["setup", "IoU, 1 image per class", "IoU, all labels"]
        else:
            keep = list(range(len(header) - 1))
        return (fmt or md_table)(header, [arm_name(a) for a in arms], [[r[j] for j in keep] for r in table])
    table = []
    for a in arms:
        line = [ci_cell(f(by.get((*a, s), []), "iou_macro")) for s in SHOTS]
        full = by.get((*a, "full"), [])
        line += [ci_cell(f(full, "dice_macro")), ci_cell(f(full, "fpr_clean"), higher_better=False)]
        table.append(line)
    star_columns(table)
    header = ["setup", "IoU, 1 image per class", "IoU, 4", "IoU, 10", "IoU, all labels", "Dice, all labels",
              "false alarms, all labels ↓"]
    if part == "labels":
        keep, header = [0, 1, 2, 3], ["setup", "1 image per class", "4", "10", "all labels"]
    elif part == "all":
        keep, header = [3, 4, 5], ["setup", "IoU", "Dice", "false alarms ↓"]
    else:
        keep = list(range(len(header) - 1))
    return (fmt or md_table)(header, [arm_name(a) for a in arms], [[r[j] for j in keep] for r in table])


def false_alarm_repeats(arms=(("sam2_hiera_l", "encoder_ft"), ("sam2_hiera_l", "lora"), ("imagenet_vitb16", "full_ft"),
                              ("mae_carinthia", "full_ft"), ("dinov2_vitb14", "lora")), shot: str = "1") -> str:
    """Question 3 page: the false-alarm rate of each repeat (seed) at `shot` labelled images per class, not averaged."""
    rows = [r for r in _read("segmentation.csv") if int(r["seed"]) in MAIN_SEEDS and not r.get("variant", "")
            and str(r["shot"]) == shot and r.get("fpr_clean", "") != ""]
    val = {(r["backbone"], r["adapt"], int(r["seed"])): (float(r["fpr_clean"]), int(float(r["n_clean"]))) for r in rows}
    seeds = sorted(MAIN_SEEDS)
    out = ["| setup | " + " | ".join(f"repeat {i + 1}" for i in range(len(seeds))) + " |", "|" + "---|" * (len(seeds) + 1)]
    for a in arms:
        cells = [f"{round(val[(*a, sd)][0] * val[(*a, sd)][1])} of {val[(*a, sd)][1]}" for sd in seeds]
        out.append(f"| {arm_name(a)} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def false_alarm_spread(shot: str = "1"):
    """(setup, its counts per repeat, n) for the first setup in table order whose false-alarm ± value at `shot` is wider
    than the whole 0-1 range, or None."""
    rows = [r for r in _read("segmentation.csv") if int(r["seed"]) in MAIN_SEEDS and not r.get("variant", "")
            and str(r["shot"]) == shot and r.get("fpr_clean", "") != ""]
    by = defaultdict(dict)
    for r in rows:
        by[(r["backbone"], r["adapt"])][int(r["seed"])] = (float(r["fpr_clean"]), int(float(r["n_clean"])))
    wide = []
    for a, d in by.items():
        c = ci_cell([v for v, _ in d.values()], higher_better=False)
        if len(d) == len(MAIN_SEEDS) and (c.hi - c.lo) / 2 > 1:
            wide.append((c.hi - c.lo, a, [round(d[s][0] * d[s][1]) for s in sorted(d)], d[min(d)][1]))
    if not wide:
        return None
    _, a, counts, n = min(wide, key=lambda w: ARM_ORDER.index(w[1]) if w[1] in ARM_ORDER else len(ARM_ORDER))
    return a, counts, n


ARM_ORDER = list(ARM_NAME)
MIN_SNR_FRACTION = "0.9"                 # Dice falls to 90 % of the setup's own clean Dice


def min_snr_repeats() -> dict[tuple[str, str], list[float]]:
    """(backbone, adapt) -> the minimum credible SNR9 of each repeat (seeds 0-2); inf = not reached on the tested grid."""
    by = defaultdict(list)
    for r in _read("min_snr.csv"):
        if int(r["seed"]) in MAIN_SEEDS and r.get("fraction", MIN_SNR_FRACTION) == MIN_SNR_FRACTION:
            by[(r["backbone"], r["adapt"])].append(float(r["min_snr9"]))
    return dict(by)


def noise_table(fmt=None) -> str:
    """Stars and 'comparable' follow the interval over the 3 repeats (Student t), as in every other table. The interval
    from resampling the test images (bootstrap) is a reference column without stars."""
    rep = min_snr_repeats()
    boot = {(r["backbone"], r["adapt"]): r for r in _read("min_snr_bootstrap.csv")}
    clean = defaultdict(list)
    for r in _read("min_snr.csv"):
        if int(r["seed"]) in MAIN_SEEDS:
            clean[(r["backbone"], r["adapt"])].append(float(r["clean_dice"]))
    reached = lambda a: all(math.isfinite(v) for v in rep[a])   # noqa: E731
    arms = sorted(rep, key=lambda a: (not reached(a), sum(rep[a]) / len(rep[a]) if reached(a) else 0.0))
    table = []
    for a in arms:
        if reached(a):
            snr = ci_cell(rep[a], higher_better=False)
        else:
            fin = sorted(v for v in rep[a] if math.isfinite(v))
            miss = len(rep[a]) - len(fin)
            snr = Cell(math.inf, math.inf, math.inf,
                       f"above the tested range in {miss} of {len(rep[a])} repeats (already below 90 % at the mildest "
                       "noise level)" + (f"; {', '.join(f'{v:.3f}' for v in fin)} in the other{'s' if len(fin) > 1 else ''}"
                                         if fin else ""), higher_better=False)
        b = boot.get(a)
        ref = (Cell(text="–") if b is None or b["snr9"] == "inf"
               else Cell(text=f"[{float(b['snr9_lo']):.3f}, {float(b['snr9_hi']):.3f}]"))
        table.append([snr, ref, ci_cell(clean[a])])
    star_columns(table)
    return (fmt or md_table)(["setup (all labels)", "minimum credible SNR9 ↓", "for reference: 95% interval from "
                              "resampling the test images", "Dice on clean images"],
                             [arm_name(a) for a in arms], table)


def noise_groups() -> tuple[list, list]:
    """(setups comparable to the most noise-tolerant one, setups comparable to the most accurate one on clean images),
    both by the interval over the 3 repeats; setups that do not reach the 90 % mark in every repeat are in neither."""
    rep = {a: v for a, v in min_snr_repeats().items() if all(math.isfinite(x) for x in v)}
    clean = defaultdict(list)
    for r in _read("min_snr.csv"):
        if int(r["seed"]) in MAIN_SEEDS:
            clean[(r["backbone"], r["adapt"])].append(float(r["clean_dice"]))

    def span(vals):
        m = mean_ci95(vals)
        h = m.ci95 if math.isfinite(m.ci95) else 0.0
        return m.mean, m.mean - h, m.mean + h

    tol = {a: span(v) for a, v in rep.items()}
    best = min(tol, key=lambda a: tol[a][0])
    tolerant = sorted((a for a in tol if tol[a][1] <= tol[best][2]), key=lambda a: tol[a][0])
    acc = {a: span(v) for a, v in clean.items()}
    top = max(acc, key=lambda a: acc[a][0])
    accurate = sorted((a for a in acc if acc[a][2] >= acc[top][1]), key=lambda a: -acc[a][0])
    return tolerant, accurate


def openworld_table(fmt=None) -> str:
    rows = [r for r in _read("openworld.csv") if r["crop_rows"] == "3" and r["feature"] in ("mean_patch", "row_mean")]
    by = defaultdict(list)
    for r in rows:
        by[(r["backbone"], r["eval_set"])].append(float(r["nmi"]))
    bbs = [b for b in BACKBONE_NAME if any(k[0] == b for k in by)]
    table = [[ci_cell(by.get((b, "all"), [])), ci_cell(by.get((b, "balanced"), []))] for b in bbs]
    star_columns(table)
    header = ["model (no training)", "NMI, all 4,590 images", "NMI, balanced subset (≤ 100 per class)"]
    return (fmt or md_table)(header, [backbone_name(b) for b in bbs], table)


def miic_table(fmt=None) -> str:
    rows = [r for r in _read("anomaly_miic.csv") if r["protocol"] == "clean" and r["adapt"] == "knn_frozen"
            and int(r["seed"]) in MAIN_SEEDS]
    by = defaultdict(list)
    for r in rows:
        by[r["backbone"]].append(r)
    bbs = sorted(by, key=lambda b: -sum(float(r["image_auroc"]) for r in by[b]) / len(by[b]))
    table = [[ci_cell([float(r["image_auroc"]) for r in by[b]]), ci_cell([float(r["pixel_auroc"]) for r in by[b]])]
             for b in bbs]
    star_columns(table)
    header = ["model (no training)", "image AUROC", "pixel AUROC"]
    return (fmt or md_table)(header, [backbone_name(b) for b in bbs], table)


NATIVE_GRID = {"dinov2_vitb14": "37×37"}      # 512 reflect-padded to 518 / 14; patch-16 ViTs 32×32; SAM2 64×64 (1024 / 16)


def miic_density_table(fmt=None, tokens: int = 64) -> str:
    """Token-density control (clean protocol): each backbone's image AUROC at its native grid (= main table) and with
    its input resized so the grid is tokens × tokens like SAM2-L; SAM2-L's native grid already is. Stars per column."""
    rows = [r for r in _read("anomaly_miic.csv") if r["protocol"] == "clean" and int(r["seed"]) in MAIN_SEEDS]
    tag = f"knn_frozen_tok{tokens}"
    by = defaultdict(list)
    for r in rows:
        by[(r["backbone"], r["adapt"])].append(float(r["image_auroc"]))
    bbs = [b for b in BACKBONE_NAME if (b, tag) in by]
    if not bbs:                                             # no control runs yet -> no table
        return ""
    bbs += ["sam2_hiera_l"] if ("sam2_hiera_l", "knn_frozen") in by else []
    table = []
    for b in bbs:
        grid = f"{tokens}×{tokens}" if b == "sam2_hiera_l" else NATIVE_GRID.get(b, "32×32")
        dense = by[(b, "knn_frozen")] if b == "sam2_hiera_l" else by.get((b, tag), [])
        table.append([Cell(text=grid), ci_cell(by.get((b, "knn_frozen"), [])), ci_cell(dense)])
    star_columns(table)
    bbs_sorted = sorted(range(len(bbs)), key=lambda i: -table[i][2].mean)
    header = ["model (no training)", "its own grid", "image AUROC, own grid", f"image AUROC, {tokens}×{tokens} grid"]
    return (fmt or md_table)(header, [backbone_name(bbs[i]) for i in bbs_sorted], [table[i] for i in bbs_sorted])


# One numbered reference list for the whole documentation (IEEE style), printed in docs/11_data_and_licences.md.
# Bibliographic data checked 2026-11-25 against the arXiv API, Crossref, DataCite and Zenodo records.
REFS = [
    ("barusco", 'M. Barusco, F. Borsatti, Y. Ben Khalifa, D. Dalle Pezze, and G. A. Susto, "Evaluating modern visual anomaly detection approaches in semiconductor manufacturing: A comparative study," arXiv:2505.07576, 2025.'),
    ("sam2", 'N. Ravi *et al.*, "SAM 2: Segment anything in images and videos," arXiv:2408.00714, 2024.'),
    ("dinov2", 'M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," arXiv:2304.07193, 2023.'),
    ("dinov3", 'O. Siméoni *et al.*, "DINOv3," arXiv:2508.10104, 2025.'),
    ("clip", 'A. Radford *et al.*, "Learning transferable visual models from natural language supervision," arXiv:2103.00020, 2021.'),
    ("mae", 'K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. Girshick, "Masked autoencoders are scalable vision learners," arXiv:2111.06377, 2021.'),
    ("bensaid", 'R. Bensaid, V. Gripon, F. Leduc-Primeau, L. Mauch, G. B. Hacene, and F. Cardinaux, "A novel benchmark for few-shot semantic segmentation in the era of foundation models," arXiv:2401.11311, 2024.'),
    ("carinthia", 'C. Kofler *et al.*, "Carinthia dataset," Zenodo, 2024, doi: 10.5281/zenodo.10715190.'),
    ("carinthia_s", 'C. Kofler and V. Hasić, "Carinthia-S dataset," Zenodo, 2025, doi: 10.5281/zenodo.16895427.'),
    ("miic_data", 'D. Cheng, "MIIC (Microscopic Images of Integrated Circuits) dataset for anomaly detection and image inpainting," DR-NTU (Data), V1, 2021, doi: 10.21979/N9/WBLTFI.'),
    ("huang", 'L. Huang *et al.*, "Joint anomaly detection and inpainting for microscopy images via deep self-supervised learning," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2021, pp. 3497–3501, doi: 10.1109/ICIP42928.2021.9506454.'),
    ("nist", 'P. Bajcsy, P. Sathe, and A. Vladar, "Detection limits for SEM image segmentation," version 1.2.2, Nat. Inst. Standards Technol., 2025, doi: 10.18434/mds2-3838.'),
    ("vit", 'A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," arXiv:2010.11929, 2020.'),
    ("resnet", 'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," arXiv:1512.03385, 2015.'),
    ("upernet", 'T. Xiao, Y. Liu, B. Zhou, Y. Jiang, and J. Sun, "Unified perceptual parsing for scene understanding," arXiv:1807.10221, 2018.'),
    ("sauvola", 'J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognit.*, vol. 33, no. 2, pp. 225–236, 2000, doi: 10.1016/S0031-3203(99)00055-2.'),
    ("lora", 'E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," arXiv:2106.09685, 2021.'),
    ("patchcore", 'K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards total recall in industrial anomaly detection," arXiv:2106.08265, 2021.'),
    ("samsem", 'C. Gehrmann *et al.*, "SAMSEM – A generic and scalable approach for IC metal line segmentation," *IACR Trans. Cryptogr. Hardw. Embed. Syst.*, vol. 2026, no. 3, pp. 122–146, 2026, doi: 10.46586/tches.v2026.i3.122-146.'),
    ("segsem", 'D. Chen *et al.*, "SegSEM: Enabling and enhancing SAM2 for SEM contour extraction," arXiv:2602.20471, 2026.'),
    ("lithoseg", 'X. He, B. Zhao, B. Li, S. Lyu, J. Shen, and Y. Lu, "LithoSeg: A coarse-to-fine framework for high-precision lithography segmentation," arXiv:2511.12005, 2025.'),
    ("icdefect", 'B. Zhao, X. Wang, S. Lyu, and Y. Lu, "Image-intrinsic priors for integrated circuit defect detection and novel class discovery via self-supervised learning," arXiv:2511.03120, 2025.'),
    ("aoissl", 'J. Figueira *et al.*, "AOI-SSL: Self-supervised framework for efficient segmentation of wire-bonded semiconductors in optical inspection," arXiv:2605.12430, 2026 (listed on arXiv as to appear in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops*, 2026).'),
    ("scirep", 'U. Krishnamoorthy, C. K. Chan, C. Sonawane, A. Vedpathak, S. Singh, and D. Varsheny, "Self-supervised multi-resolution learning for label-agnostic morphology representation and clustering of semiconductor thin-film SEM defects," *Sci. Rep.*, vol. 16, no. 1, Art. no. 17881, 2026, doi: 10.1038/s41598-026-46947-3.'),
]
REF_NO = {key: i + 1 for i, (key, _) in enumerate(REFS)}
LIT_KEYS = ("samsem", "segsem", "lithoseg", "icdefect", "aoissl", "scirep", "barusco")   # cited by the tables below


def cite(key: str) -> str:
    return f"[{REF_NO[key]}]"


def references(keys=None) -> str:
    """The numbered list; keys = a subset (results/leaderboard.md lists only what its tables cite, same numbers)."""
    rows = [(REF_NO[k], t) for k, t in REFS if keys is None or k in keys]
    return "<br>\n".join(f"[{n}] {t}" for n, t in sorted(rows)) + "\n"


def literature_table(level: str = "###") -> str:
    c = cite
    return (
        f"{level} Published reference numbers\n\n"
        "These come from different data, splits and protocols, so they cannot be compared directly with this "
        "benchmark. Values are quoted as printed in each paper: some use a 0–1 scale (IoU 0.884), others percent "
        "(IoU 89.6).\n\n"
        "| source | ref | setting | reported |\n|---|---|---|---|\n"
        f"| SAMSEM | {c('samsem')} | IC metal-line SEM, SAM2 fine-tuned on 7 ICs | error rate as low as 0.72 % on images of the same ICs and as low as 5.53 % on 7 unseen ICs |\n"
        f"| SegSEM | {c('segsem')} | SAM2, encoder-only fine-tune, 60 production SEM images | IoU 0.884, F1 0.941 |\n"
        f"| LithoSeg | {c('lithoseg')} | lithography SEM, \"Extreme\" test split | IoU 89.6 |\n"
        f"| IC-DefectNCD | {c('icdefect')} | IC SEM anomaly detection, BEOL stage, 1 / 4 / all training images (k-shot) | image AUROC 92.7 / 95.3 / 97.6 |\n"
        f"| AOI-SSL | {c('aoissl')} | optical inspection of wire bonds; in-domain MAE (FasterViT-0 + UPerNet) vs ImageNet-supervised ResNet18 + U-Net++ | mIoU 60.3 vs 52.4 |\n"
        f"| Krishnamoorthy et al. | {c('scirep')} | Carinthia, grouping without labels into 6 groups | NMI 0.203 (self-supervised); texture baselines 0.21–0.29 |\n"
        f"| Barusco et al. | {c('barusco')} | MIIC anomaly detection | image AUROC CFA 99.0, PatchCore 93.3, PaDiM 84.9 |\n\n")


HOW_TO_READ_LINK = ("How to read these tables (± values, ★, ↓): "
                    "[models and terms]({page2}#how-to-read-the-tables).\n\n")
Q1_TABLE = "03_q1_labelled_images.md#table-1-outlining-defects-from-few-labelled-images"


def _generated(base: str) -> str:
    return f"_Full tables, per-class columns and supplementary tables: [results/tables.md]({base}tables.md)._\n\n"


def _how(base: str) -> str:
    return HOW_TO_READ_LINK.format(page2="../docs/02_models_and_terms.md" if base == "" else "02_models_and_terms.md")


def seg_note(dice: bool = True) -> str:
    """The notes under Table 1 as a short list (question 3 shows no Dice column, so it leaves Dice out)."""
    return ("\n- " + ("IoU and Dice are" if dice else "IoU is") + " averaged over defect classes 1, 3 and 4 on the "
            "test images of split A.\n"
            "- \"–\" means the setup was not run at that amount of labels. Sauvola and SAM2 zero-shot use no training "
            "labels, so their single result is under all labels. ResNet-50 + UPerNet was trained with all labels only.\n"
            "- With 1, 4 and 10 images the model is scored as it is at the end of training. With all labels it is scored "
            "at the training step that did best on the validation images (images kept apart from training and from "
            "the test, used only to pick that step).\n"
            "- A false alarm is a defect-free (class 6) test image on which the model marks at least one pixel.\n")


def seg_block(base: str) -> str:
    return ("### Table 1. Outlining defects from few labelled images\n\n"
            "Carinthia-S, split A, 14 setups, 3 repeats.\n\n"
            "**Table 1a. IoU at each number of labelled images per class**\n\n" + segmentation_table(part="labels")
            + "\n**Table 1b. With all labels**\n\n" + segmentation_table(part="all") + seg_note()
            + "- CLIP's false alarms at 1, 4 and 10 images sit at the right edge of the image "
            f"([results/tables.md]({base}tables.md)).\n\n")


def pretrain_block(base: str) -> str:
    """Question 2: the two full fine-tuning ViT starting points side by side, one row per label amount, with the CI-overlap word."""
    rows = [r for r in _read("segmentation.csv") if int(r["seed"]) in MAIN_SEEDS and not r.get("variant", "")]
    by = defaultdict(list)
    for r in rows:
        by[(r["backbone"], r["adapt"], str(r["shot"]))].append(float(r["iou_macro"]))
    labels, table = [], []
    for s in SHOTS:
        inet, mae = by.get(("imagenet_vitb16", "full_ft", s), []), by.get(("mae_carinthia", "full_ft", s), [])
        if not inet or not mae:
            continue
        a, b = mean_ci95(mae), mean_ci95(inet)
        ah, bh = (a.ci95 if math.isfinite(a.ci95) else 0.0), (b.ci95 if math.isfinite(b.ci95) else 0.0)
        word = "higher" if a.mean - ah > b.mean + bh else "lower" if a.mean + ah < b.mean - bh else "comparable"
        labels.append("all" if s == "full" else s)
        table.append([ci_cell(inet), ci_cell(mae), Cell(text=word)])
    return ("### Table 1 (excerpt). ViT (ImageNet) against MAE (Carinthia), both with full fine-tuning\n\n"
            + md_table(["labelled images per class", "IoU, ViT (ImageNet)", "IoU, MAE (Carinthia)",
                        "MAE (Carinthia) compared with ViT (ImageNet)"], labels, table)
            + f"\nSame runs as Table 1 on the [question 1 page]({Q1_TABLE}). "
            "\"higher\" / \"lower\" only where the 95% intervals do not overlap.\n\n")


def false_alarm_block(base: str) -> str:
    spread = false_alarm_spread("1")
    wide = ""
    if spread:
        a, counts, n = spread
        wide = ("At 1 image per class some ± values are wider than the whole 0–1 range, because the 3 repeats disagree "
                f"(for example {arm_prose(a)}: {_and([str(c) for c in counts])} of {n} images). The per-repeat table "
                "below shows the counts.\n\n")
    return ("### Table 1 (excerpt). False alarms on defect-free images\n\n"
            "**False-alarm rate at each number of labelled images per class** (lower is better)\n\n"
            + segmentation_table(compact=True, part="alarms")
            + "\n**IoU at 1 labelled image per class and with all labels**\n\n"
            + segmentation_table(compact=True, part="iou")
            + seg_note(dice=False) + f"- All columns, Dice included: Table 1 on the [question 1 page]({Q1_TABLE}).\n\n"
            + wide +
            "#### False alarms in each repeat at 1 labelled image per class\n\n"
            "Defect-free test images with a false alarm, out of the defect-free test images of that repeat. The averages "
            "above hide that the repeats disagree.\n\n" + false_alarm_repeats() + "\n")


def noise_block(base: str) -> str:
    tolerant, accurate = noise_groups()
    both = [a for a in tolerant if a in accurate]
    names = lambda arms: " and ".join(arm_prose(a) for a in arms)   # noqa: E731
    return ("### Table 2. Noise robustness\n\n"
            "Split C: the split-A test images with Poisson noise and reduced contrast added, the 12 trained setups with "
            "all labels, 3 repeats.\n\n"
            "SNR9 is a contrast-to-noise ratio, (mean of the defect area − mean of the background) / standard deviation of "
            "the background: a larger "
            "value means a cleaner image. The **minimum credible SNR9** of a setup is the SNR9 at which its Dice falls to "
            "90 % of its **own** clean Dice, so a lower value means the setup tolerates more noise. Always read it next to "
            "the clean Dice.\n\n"
            "The columns \"minimum credible SNR9\" and \"Dice on clean images\" give the average ± the 95% interval "
            "over the 3 repeats, and ★ follows that interval, as in every other table. The column \"for reference\" "
            "carries no ★. It is the 95% interval from resampling the test images 1,000 times (bootstrap) with the "
            "trained models fixed, so it does not include the differences between training runs and is narrower.\n\n"
            + noise_table()
            + f"\n{len(tolerant)} setup{'s are' if len(tolerant) != 1 else ' is'} comparable at tolerating the most noise"
            + (f". Of these, {names(both)} {'are' if len(both) > 1 else 'is'} also comparable to the best on clean images.\n\n"
               if both else ", and none of them is comparable to the best on clean images.\n\n")
            + "SNR4 is an extra measure, shown only in a separate figure "
            f"([results/figures/dice_vs_snr4.png]({base}figures/dice_vs_snr4.png)), because it does not always go down "
            f"when the contrast is reduced. Figure: [results/figures/dice_vs_snr.png]({base}figures/dice_vs_snr.png).\n\n")


def openworld_block(base: str) -> str:
    data = "../" if base in ("", "../results/") else ""
    return ("### Table 3. Grouping without labels\n\n"
            "Split B, k-means with the true number of classes, no training.\n\n" + openworld_table()
            + "\nThe intervals reflect the random start of k-means only. Row-mean brightness is the lower reference. SAM2 "
            "was not run in this experiment. 4,590 = the 4,591 "
            "Carinthia images minus one class-6 image with an inconsistent mask, excluded from every split "
            f"([data/annotation_anomalies.csv]({data}data/annotation_anomalies.csv)).\n\n")


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def miic_original() -> str:
    """Image AUROC under the 'original' protocol (bank drawn from the training folder as distributed), compared with
    the clean protocol of Table 4: lower / overlap follow the 95% CIs over the 3 repeats, as everywhere else."""
    by, clean = defaultdict(list), defaultdict(list)
    for r in _read("anomaly_miic.csv"):
        if r["adapt"] == "knn_frozen" and int(r["seed"]) in MAIN_SEEDS and r["protocol"] in ("original", "clean"):
            (by if r["protocol"] == "original" else clean)[r["backbone"]].append(float(r["image_auroc"]))
    if not by:
        return ""
    order = sorted(by, key=lambda b: -sum(by[b]) / len(by[b]))
    orig = {b: ci_cell(by[b]) for b in order}
    ref = {b: ci_cell(clean[b]) for b in order}
    lower = [b for b in order if orig[b].mean < ref[b].mean]
    wider = all(orig[b].hi - orig[b].lo > ref[b].hi - ref[b].lo for b in order)
    apart = [_MODEL[b] for b in order if orig[b].hi < ref[b].lo or orig[b].lo > ref[b].hi]
    overlap = [_MODEL[b] for b in order if _MODEL[b] not in apart]
    out = ("With the training folder as distributed, which contains the test images, the same method gives: "
           + ", ".join(f"{_MODEL[b]} {orig[b].text}" for b in order) + ". ")
    out += ("Every model has a lower average" if len(lower) == len(order) else
            f"{_and([_MODEL[b] for b in lower])} {'has' if len(lower) == 1 else 'have'} a lower average" if lower else
            "No model has a lower average")
    out += ", and the repeats vary more. " if wider else ". "
    if apart and overlap:
        out += f"The intervals do not overlap for {_and(apart)}; for {_and(overlap)} they overlap."
    elif apart:
        out += "The intervals do not overlap for any model."
    else:
        out += "The intervals overlap for every model."
    return out + "\n\n"


def miic_block(base: str) -> str:
    dens = miic_density_table()
    data = "../" if base in ("", "../results/") else ""
    return "".join([
        "### Table 4. Spotting abnormal images on MIIC\n\n",
        "1,272 normal and 116 abnormal test images. The reference set holds 2,000 normal training images and no test "
        f"image (the \"clean\" protocol, [data/DATASET.md]({data}data/DATASET.md#miic)). Each test square is compared "
        "with its nearest reference square.\n\n",
        miic_table(),
        "\nPixel AUROC asks the same question for single pixels: how well the map separates abnormal pixels from "
        "normal ones, from 0.5 (guessing) to 1 (perfect). It is near its ceiling for every model.\n\n", miic_original(),
        f"For context, Barusco et al. {cite('barusco')} (Table 3, same division into normal training and test images) "
        "report image AUROC 0.990 for CFA, 0.933 for PatchCore and 0.849 for PaDiM, printed there as percent. These are "
        "methods built for anomaly detection and trained on the normal images, and half of their test set also "
        "serves as validation. The best of them is higher than every value above.\n\n",
        *(["#### Table 4b. The same 64×64 grid for every model\n\n", dens,
           "\nSAM2 enlarges each 512 × 512-pixel image to 1024 × 1024 pixels and describes it as a 64×64 grid of "
           "squares, one square per 16 × 16 pixels. In Table 4 the ViT-B models see a 32×32 grid (DINOv2 37×37). Here "
           "their input is enlarged to 1024 × 1024 pixels (DINOv2: 896 × 896), so every model has a 64×64 grid. The "
           "reference set and the scoring are unchanged.\n\n"] if dens else []),
    ])


def render(base: str = "") -> str:
    """results/leaderboard.md: every table in full, links relative to results/, and the references its tables cite."""
    return "".join([
        "[Home](../README.md)\n\n# Leaderboard\n\n", _generated(base), _how(base), seg_block(base), noise_block(base), openworld_block(base), miic_block(base),
        literature_table(), "Reference numbers follow the reference list on the "
        "[data and licences page](../docs/11_data_and_licences.md#references):\n\n", references(LIT_KEYS),
    ])


# Documentation pages (docs/, one page per question): which generated block goes between which markers.
DOCS = REPO / "docs"
PAGE_BASE = "../results/"                                  # link prefix from docs/ to results/


def page_blocks() -> dict[str, list[tuple[str, str]]]:
    b = PAGE_BASE
    lead = _generated(b) + _how(b)
    return {
        "03_q1_labelled_images.md": [("TABLES", lead + seg_block(b))],
        "04_q2_in_domain_pretraining.md": [("TABLES", lead + pretrain_block(b))],
        "05_q3_false_alarms.md": [("TABLES", lead + false_alarm_block(b))],
        "06_q4_image_noise.md": [("TABLES", lead + noise_block(b))],
        "07_q5_grouping_without_labels.md": [("TABLES", lead + openworld_block(b))],
        "08_q6_other_dataset.md": [("TABLES", lead + miic_block(b))],
        "09_benchmark_design.md": [("LITERATURE", literature_table(level="##"))],
        "11_data_and_licences.md": [("REFERENCES", references())],
    }


def markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:BEGIN -->", f"<!-- {name}:END -->"


def inject(readme: str, block: str, begin: str = BEGIN, end: str = END) -> str:
    if begin not in readme or end not in readme:
        raise ValueError(f"page needs the markers {begin} ... {end}")
    head, rest = readme.split(begin, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{begin}\n{block}{end}{tail}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    block = render(base="")                     # results/leaderboard.md: links relative to results/
    pages = {}
    for name, blocks in page_blocks().items():
        p = DOCS / name
        old = p.read_text(encoding="utf-8")
        new = old
        for marker, text in blocks:
            new = inject(new, text, *markers(marker))
        pages[p] = (old, new)
    if a.check:
        stale = [p.name for p, (o, n) in pages.items() if o != n]
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != block:
            stale.append(OUT.name)
        print(("stale: " + ", ".join(stale)) if stale else "up to date")
        return int(bool(stale))
    OUT.write_text(block, encoding="utf-8")
    for p, (o, n) in pages.items():
        if o != n:
            p.write_text(n, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} and the generated blocks of {len(pages)} docs pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
