"""results/make_tables.py — generate results/tables.md from results/raw_csv/*.csv. Never hand-edit tables.md.

Each CSV holds one row per run. Rows are grouped by every non-metric column except the seed/run columns
(typically backbone, adapt, shot); every numeric metric column is reported as mean ± 95% CI (Student t over
seeds, n shown). Per-class columns (*_cls<c>) are listed next to the macro/micro columns.

    python results/make_tables.py            # writes results/tables.md
    python results/make_tables.py --check    # exit 1 if tables.md is stale (for CI)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys

import numpy as np
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eval import format_mean_ci, mean_ci95  # noqa: E402

RAW = HERE / "raw_csv"
OUT = HERE / "tables.md"
SKIP_COLS = {"seed", "shot_seed", "run_id", "timestamp", "n_images", "bf1_tol_px", "params"}  # params = per-run free text (best_epoch, chosen grid point)
TAG_COLS = ("backbone", "adapt", "shot")
# numeric columns that describe the SETTING, not a result (open-world, MIIC and noise CSVs): grouped on, never averaged
SETTING_COLS = {"crop_rows", "lam", "contrast", "fraction", "k_true"}
COUNT_COLS = {"n_clean", "trainable_params", "n_bank_images", "n_test_normal", "n_test_abnormal"}


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _col_kind(rows: list[dict], col: str) -> str:
    if col in SKIP_COLS:
        return "skip"
    if col.startswith("n_cls") or col in COUNT_COLS:
        return "count"          # per-class test n, shown as an integer (range if it varies across runs)
    if col in TAG_COLS or col in SETTING_COLS or col == "macro_classes":
        return "key"
    vals = [r[col] for r in rows if r.get(col, "") != ""]
    if vals and all(_is_number(v) for v in vals):
        return "metric"
    return "key"


MAIN_SEEDS = {0, 1, 2}   # main tables use split/sampling seeds 0-2 only; 1-shot seeds 3-4 -> supplementary tables
RUN_COLS = {"run_id", "seed", "backbone", "adapt", "shot"}   # a "run CSV" (one row per training run) has these columns


def is_run_csv(path: Path) -> bool:
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    return RUN_COLS <= set(header)


def summarize_csv(path: Path, keep=None) -> tuple[list[str], list[str], list[list[str]]]:
    """-> (key column names + 'n_runs', metric column names, table rows as strings). `keep(row) -> bool` filters rows."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if keep is not None:
        rows = [r for r in rows if keep(r)]
    if not rows:
        return [], [], []
    if any(str(r.get("placeholder", "")).strip().lower() in ("true", "1") for r in rows):
        raise ValueError(f"{path}: contains placeholder rows (placeholder rows are STOP markers, not results)")
    cols = list(rows[0].keys())
    kinds = {c: _col_kind(rows, c) for c in cols}
    keys = [c for c in cols if kinds[c] == "key"]
    metrics = [c for c in cols if kinds[c] in ("metric", "count")]
    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for r in rows:
        groups.setdefault(tuple(r.get(c, "") for c in keys), []).append(r)
    table = []
    for k, rs in groups.items():
        line = list(k) + [str(len(rs))]
        for m in metrics:
            vals = [float(r[m]) for r in rs if r.get(m, "") != "" and not math.isnan(float(r[m]))]
            if kinds[m] == "count":
                ints = sorted({int(v) for v in vals})
                line.append("-" if not ints else (str(ints[0]) if len(ints) == 1 else f"{ints[0]}–{ints[-1]}"))
            else:
                line.append(format_mean_ci(mean_ci95(vals)))
        table.append(line)
    return keys + ["n_runs"], metrics, table


NOTES = {  # footnotes printed under a main table
    "segmentation.csv": "Note: clip_vitb16 / linear_head k-shot fpr_clean (0.79-0.91, mean over seeds) is reported as measured. 93-98 % of "
                        "those false-alarm pixels lie in the right-most 48 px of the image; cropping the input by 48 px moves "
                        "them to the new right edge, also when the crop needs no padding (table 'supplementary: CLIP right-edge false alarms' below). "
                        "Figure: results/figures/qual_failure_clip.png.",
    "min_snr.csv": "Note: min_snr9 (SNR9 = CNR) is the primary minimum credible SNR (Dice reaches 90 % of the arm's own "
                   "clean Dice). min_snr4 is supplementary only: SNR4 = mu_F / sigma_B does not subtract the substrate level, so "
                   "lowering contrast shrinks sigma_B while mu_F stays near it and SNR4 rises; Dice is not monotone in SNR4 and "
                   "most arms report inf. SNR4 is usable only at fixed contrast. 'inf' = threshold not reached on the grid. "
                   "Bootstrap 95 % CIs: results/raw_csv/min_snr_bootstrap.csv. Figures: dice_vs_snr.png (SNR9), "
                   "dice_vs_snr4.png (SNR4, Rose line).",
}


def clip_right_edge_table(path: Path, seg_path: Path):
    """Supplementary table: fpr_clean per shot, mean ± 95% CI over seeds: GPU value from segmentation.csv (= main table),
    then the CPU recompute (base) and the three right-edge variants of scripts/clip_right_edge_check.py."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gpu: dict = {}
    with open(seg_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["backbone"] == "clip_vitb16" and r["adapt"] == "linear_head" and not r.get("variant", "") \
                    and int(r["seed"]) in MAIN_SEEDS:
                gpu.setdefault(str(r["shot"]), []).append(float(r["fpr_clean"]))
    per: dict = {}
    for r in rows:
        per.setdefault((r["shot"], r["seed"]), []).append(r)
    table = []
    for shot in ("1", "4", "10", "full"):
        seeds = sorted({s for (sh, s) in per if sh == shot})
        line = [shot, str(len(seeds)), format_mean_ci(mean_ci95(gpu.get(shot, [])))]
        for k in ("base", "masked", "cropped", "nopad"):
            vals = [float(np.mean([int(r[f"fp_area_{k}"]) > 0 for r in per[(shot, s)]])) for s in seeds]
            line.append(format_mean_ci(mean_ci95(vals)))
        table.append(line)
    return ["shot", "n_seeds"], ["fpr_clean GPU (main table)", "CPU recompute", "right 48 px masked",
                                 "input cropped 48 px (428, padded)", "input cropped to 464 (no padding)"], table


def render(raw_dir: Path = RAW) -> str:
    parts = ["# Results tables\n\n",
             "Values: mean ± 95% CI half-width over runs/seeds (Student t); `(n=1, no CI)` marks single runs (no CI is reported). "
             "Per-class columns (`*_cls<c>`) sit next to macro (mean over classes) and micro (mean over images).\n"]
    csvs = sorted(Path(raw_dir).glob("*.csv"))
    if not csvs:
        parts.append("\n_No CSV files in results/raw_csv/ yet._\n")
    run_csvs = [p for p in csvs if is_run_csv(p)]
    other = [p for p in csvs if p not in run_csvs]

    def emit(title: str, keys, metrics, table) -> None:
        parts.append(f"\n## {title}\n")
        if not table:
            parts.append("\n_empty_\n")
            return
        header = keys + metrics
        parts.append("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for line in table:
            parts.append("| " + " | ".join(line) + " |\n")

    main_keep = lambda r: int(r["seed"]) in MAIN_SEEDS   # noqa: E731
    for p in run_csvs:
        emit(f"{p.name} (seeds 0-2)", *summarize_csv(p, main_keep))
        if p.name in NOTES:
            parts.append(f"\n_{NOTES[p.name]}_\n")
    for p in run_csvs:
        extra = lambda r: str(r["shot"]) == "1"   # noqa: E731
        with open(p, newline="", encoding="utf-8") as f:
            has_more = any(int(r["seed"]) not in MAIN_SEEDS for r in csv.DictReader(f))
        if has_more:
            parts.append("\n_Supplementary: 1-shot with every sampling seed that exists (seeds 0-4 where they exist)._\n")
            emit(f"supplementary: {p.name}, 1-shot, all seeds", *summarize_csv(p, extra))
    cre = Path(raw_dir) / "clip_right_edge.csv"
    if cre.exists():
        parts.append("\n_Supplementary (CPU diagnostic, no retraining): CLIP ViT-B/16 linear head, clean test images, k-shot = last "
                     "checkpoint, full = val-best; CPU recompute = fp32 on CPU, differs from the GPU bf16 run by at most one clean image per run; `scripts/clip_right_edge_check.py`._\n")
        emit("supplementary: CLIP right-edge false alarms", *clip_right_edge_table(cre, Path(raw_dir) / "segmentation.csv"))
    boot = Path(raw_dir) / "min_snr_bootstrap.csv"
    if boot.exists():
        with open(boot, newline="", encoding="utf-8") as f:
            br = list(csv.DictReader(f))
        clean: dict = {}
        with open(Path(raw_dir) / "min_snr.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                clean.setdefault((r["backbone"], r["adapt"]), []).append(float(r["clean_dice"]))
        fmt = lambda v, lo, hi: "inf (not reached)" if v == "inf" else f"{float(v):.3f} [{lo}, {hi}]"   # noqa: E731
        br.sort(key=lambda r: float(r["snr9"]))
        table = [[r["backbone"], r["adapt"], r["n_seeds"], format_mean_ci(mean_ci95(clean.get((r["backbone"], r["adapt"]), []))),
                  fmt(r["snr9"], r["snr9_lo"], r["snr9_hi"]), r["snr9_dropped"],
                  fmt(r["snr4"], r["snr4_lo"], r["snr4_hi"]), r["snr4_dropped"]] for r in br]
        parts.append("\n_Minimum credible SNR = SNR at which the isotonic Dice(log SNR) curve reaches 90 % of "
                     "the arm's clean Dice; mean over seeds, [image-level bootstrap 95 % CI, 1000 replicates]; lower = more "
                     "noise-tolerant. SNR9 is primary; SNR4 is supplementary only (not monotone under the contrast model). "
                     "`dropped` = replicates where the threshold is never reached._\n")
        emit("minimum credible SNR (bootstrap)", ["backbone", "adapt", "n_seeds"],
             ["clean Dice macro", "min SNR9 (primary)", "SNR9 dropped", "min SNR4 (supplementary)", "SNR4 dropped"], table)
    if other:
        parts.append("\n## Other result files (diagnostics, one row per image / epoch; not summarised here)\n\n")
        for p in other:
            with open(p, newline="", encoding="utf-8") as f:
                n = sum(1 for _ in csv.DictReader(f))
            parts.append(f"- `results/raw_csv/{p.name}`: {n} rows\n")
    return "".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if the existing file is stale")
    a = ap.parse_args(argv)
    text = render(a.raw)
    if a.check:
        stale = not a.out.exists() or a.out.read_text(encoding="utf-8") != text
        print("stale" if stale else "up to date")
        return 1 if stale else 0
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
