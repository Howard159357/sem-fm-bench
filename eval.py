"""eval.py — segmentation metrics for SEM-FM-Bench.

Per-image binary metrics
    iou(pred, gt)            intersection / union
    dice(pred, gt)           2*|P&G| / (|P|+|G|)
    bf1(pred, gt, tol=2)     boundary F1 at tolerance `tol` px (Csurka et al. 2013 / MATLAB bfscore):
                             precision = share of predicted boundary pixels within `tol` (Euclidean) of a GT boundary pixel,
                             recall    = share of GT boundary pixels within `tol` of a predicted boundary pixel.
    assd(pred, gt)           average symmetric surface distance in px:
                             (sum_p d(p, dG) + sum_g d(g, dP)) / (|dP| + |dG|)

Boundary definition (used by bf1 and assd): a foreground pixel is a boundary pixel if at least one of its
4-neighbours is background *or lies outside the image* (scipy binary_erosion with border_value=0, i.e. the
image border counts as background, like MATLAB bwperim). Distances come from the exact Euclidean distance
transform (scipy.ndimage.distance_transform_edt).

Empty-mask conventions (documented, configurable where it matters)
    both empty        iou = dice = 1.0 (`empty_value`), bf1 = 1.0, assd = 0.0
    exactly one empty iou = dice = 0.0, bf1 = 0.0, assd = NaN (`assd_empty`) -> aggregate with nanmean
    Carinthia class 6 (defect-free, empty GT) is NOT averaged into the region metrics at all:
    it is reported as `fpr_clean`, the share of clean images with any predicted defect pixel. The main-table macro
    averages classes 1, 3, 4 only (classes 2 and 5 have 8 and 4 images); `macro_all` averages classes 1-5.

Aggregation (per-class AND macro side by side)
    per_class_metrics()      multi-class label maps -> one binary metric set per class + macro (nanmean over classes)
    aggregate_by_class()     per-image records tagged with the image-level defect class (Carinthia-S masks are
                             binary; "class" is the image's defect class) -> per-class mean, macro (mean over
                             classes) and micro (mean over all images)
    mean_ci95()              mean +- 95% CI half-width (Student t, n-1 df) over >=3 seeds

CLI
    python eval.py --pred DIR --gt DIR [--classes images.csv] [--tol 2] --out results/raw_csv/seg.csv \
                   --seed 0 --backbone resnet50 --adapt full_ft --shot full
    Appends ONE row per run (seed, backbone, adapt, shot, n_images, per-class and macro metrics) to --out.
    Mask files are matched by file stem; any non-zero pixel is foreground.

Only numpy + scipy are required (torch tensors are accepted and converted).
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

METRIC_NAMES = ("iou", "dice", "bf1", "assd")
ALL_METRIC_KEYS = ("iou", "dice", "bf1", "bf1_precision", "bf1_recall", "assd")
IMAGE_EXTS = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".npy"}


# --------------------------------------------------------------------------- helpers
def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):  # torch tensor
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def _to_bool(a, name: str = "mask") -> np.ndarray:
    """Accept numpy / torch / list; squeeze a singleton channel; return a 2-D bool array."""
    a = _to_numpy(a)
    if a.ndim == 3:
        if a.shape[0] == 1:
            a = a[0]
        elif a.shape[-1] == 1:
            a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D (H, W) or have a singleton channel, got shape {a.shape}")
    return a if a.dtype == bool else a.astype(bool)


def _pair(pred, gt) -> tuple[np.ndarray, np.ndarray]:
    p, g = _to_bool(pred, "pred"), _to_bool(gt, "gt")
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != gt shape {g.shape}")
    return p, g


def binarize(prob, thr: float = 0.5) -> np.ndarray:
    """Soft prediction map -> bool mask (strictly greater than `thr`)."""
    return _to_numpy(prob) > thr


_CROSS = ndi.generate_binary_structure(2, 1)  # 4-connectivity


def boundary(mask) -> np.ndarray:
    """Boundary pixels of a binary mask: foreground pixels with a 4-neighbour that is background or off-image."""
    m = _to_bool(mask)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    return m & ~ndi.binary_erosion(m, structure=_CROSS, border_value=0)


def _surface_distances(pb: np.ndarray, gb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d(p -> boundary G) for every pred boundary pixel and d(g -> boundary P) for every GT boundary pixel.

    Both boundaries must be non-empty (callers handle the empty cases).
    """
    d_p2g = ndi.distance_transform_edt(~gb)[pb]
    d_g2p = ndi.distance_transform_edt(~pb)[gb]
    return d_p2g, d_g2p


# --------------------------------------------------------------------------- region metrics
def iou(pred, gt, empty_value: float = 1.0) -> float:
    """Intersection over union. Both masks empty -> `empty_value` (default 1.0)."""
    p, g = _pair(pred, gt)
    union = np.count_nonzero(p | g)
    if union == 0:
        return float(empty_value)
    return float(np.count_nonzero(p & g) / union)


def dice(pred, gt, empty_value: float = 1.0) -> float:
    """Dice / F1 over pixels. Both masks empty -> `empty_value` (default 1.0)."""
    p, g = _pair(pred, gt)
    denom = np.count_nonzero(p) + np.count_nonzero(g)
    if denom == 0:
        return float(empty_value)
    return float(2.0 * np.count_nonzero(p & g) / denom)


# --------------------------------------------------------------------------- boundary metrics
def bf1_pr(pred, gt, tol: float = 2.0) -> tuple[float, float, float]:
    """Return (F1, precision, recall) of the boundary match at tolerance `tol` px."""
    p, g = _pair(pred, gt)
    pb, gb = boundary(p), boundary(g)
    n_p, n_g = int(pb.sum()), int(gb.sum())
    if n_p == 0 and n_g == 0:
        return 1.0, 1.0, 1.0
    if n_p == 0 or n_g == 0:
        return 0.0, 0.0, 0.0
    d_p2g, d_g2p = _surface_distances(pb, gb)
    precision = float(np.mean(d_p2g <= tol))
    recall = float(np.mean(d_g2p <= tol))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return float(f1), precision, recall


def bf1(pred, gt, tol: float = 2.0) -> float:
    """Boundary F1 at tolerance `tol` px (default 2 -> "BF1@2px")."""
    return bf1_pr(pred, gt, tol)[0]


def assd(pred, gt, assd_empty: float = math.nan) -> float:
    """Average symmetric surface distance (px). Both empty -> 0.0; exactly one empty -> `assd_empty` (NaN)."""
    p, g = _pair(pred, gt)
    pb, gb = boundary(p), boundary(g)
    n_p, n_g = int(pb.sum()), int(gb.sum())
    if n_p == 0 and n_g == 0:
        return 0.0
    if n_p == 0 or n_g == 0:
        return float(assd_empty)
    d_p2g, d_g2p = _surface_distances(pb, gb)
    return float((d_p2g.sum() + d_g2p.sum()) / (n_p + n_g))


# --------------------------------------------------------------------------- bundles
def segmentation_metrics(pred, gt, tol: float = 2.0, empty_value: float = 1.0,
                         assd_empty: float = math.nan) -> dict[str, float]:
    """All four metrics (+ BF1 precision/recall) for one binary mask pair."""
    p, g = _pair(pred, gt)
    f1, prec, rec = bf1_pr(p, g, tol)
    return {
        "iou": iou(p, g, empty_value),
        "dice": dice(p, g, empty_value),
        "bf1": f1,
        "bf1_precision": prec,
        "bf1_recall": rec,
        "assd": assd(p, g, assd_empty),
        "pred_area": int(np.count_nonzero(p)),   # used for the clean-image false-positive rate
        "gt_area": int(np.count_nonzero(g)),
    }


def per_class_metrics(pred_label, gt_label, classes: Sequence[int], ignore_index: int | None = None,
                      tol: float = 2.0, skip_absent: bool = True) -> dict:
    """Multi-class label maps -> {"per_class": {c: metrics}, "macro": metrics}.

    A class absent from both pred and gt is reported as NaN and skipped in the macro mean when `skip_absent`,
    so the empty-mask convention does not inflate the macro score. Pixels equal to `ignore_index` in gt are
    excluded from both masks.
    """
    pl, gl = _to_numpy(pred_label), _to_numpy(gt_label)
    if pl.shape != gl.shape:
        raise ValueError(f"pred shape {pl.shape} != gt shape {gl.shape}")
    valid = np.ones_like(gl, dtype=bool) if ignore_index is None else gl != ignore_index
    per_class: dict[int, dict[str, float]] = {}
    for c in classes:
        p, g = (pl == c) & valid, (gl == c) & valid
        if skip_absent and not p.any() and not g.any():
            per_class[c] = {k: math.nan for k in ALL_METRIC_KEYS}
            continue
        per_class[c] = segmentation_metrics(p, g, tol=tol)
    macro = {k: float(np.nanmean([m[k] for m in per_class.values()])) if per_class else math.nan
             for k in ALL_METRIC_KEYS}
    return {"per_class": per_class, "macro": macro}


MAIN_MACRO_CLASSES: tuple[str, ...] = ("1", "3", "4")   # Carinthia main-table macro
CLEAN_CLASSES: tuple[str, ...] = ("6",)                  # defect-free images: excluded from region metrics, get fpr_clean


def aggregate_by_class(records: Iterable[Mapping], class_key: str = "cls", metrics: Sequence[str] = METRIC_NAMES,
                       macro_classes: Sequence[str] | None = None, clean_classes: Sequence[str] = ()) -> dict:
    """Per-image records (each carrying `class_key` and the metric values) ->
    {"per_class": {c: {m: nanmean}}, "n_per_class": {c: n},
     "macro":     {m: mean over `macro_classes`}            (main table; defaults to every non-clean class),
     "macro_all": {m: mean over every non-clean class}      (supplementary),
     "micro":     {m: mean over all non-clean images},
     "fpr_clean": share of clean-class images with any predicted pixel (NaN if no clean images), "n_clean": n}.

    Region metrics (IoU/Dice/BF1/ASSD) average over defect classes only; defect-free images
    (class 6, empty GT) are reported as an image-level false-positive rate instead. Per-class rows are still
    produced for every class, clean ones included, so tables can list them with their n.
    """
    clean = {str(c) for c in clean_classes}
    by_cls: dict = defaultdict(lambda: defaultdict(list))
    all_vals: dict = defaultdict(list)
    n_per_class: dict = defaultdict(int)
    clean_fp: list[float] = []
    for r in records:
        c = str(r[class_key])
        n_per_class[c] += 1
        for m in metrics:
            by_cls[c][m].append(float(r[m]))
            if c not in clean:
                all_vals[m].append(float(r[m]))
        if c in clean:
            clean_fp.append(1.0 if float(r.get("pred_area", math.nan)) > 0 else 0.0)
    per_class = {c: {m: float(np.nanmean(v[m])) for m in metrics} for c, v in by_cls.items()}
    defect = [c for c in per_class if c not in clean]
    main = [str(c) for c in macro_classes if str(c) in per_class and str(c) not in clean] if macro_classes else defect

    def _macro(cls_list):
        return {m: float(np.nanmean([per_class[c][m] for c in cls_list])) if cls_list else math.nan for m in metrics}

    micro = {m: float(np.nanmean(all_vals[m])) if all_vals[m] else math.nan for m in metrics}
    return {"per_class": per_class, "n_per_class": dict(n_per_class), "macro": _macro(main), "macro_classes": main,
            "macro_all": _macro(defect), "macro_all_classes": defect, "micro": micro,
            "fpr_clean": float(np.mean(clean_fp)) if clean_fp else math.nan, "n_clean": len(clean_fp)}


class MeanCI(NamedTuple):
    mean: float
    ci95: float   # half-width; NaN when n < 2
    std: float    # sample std (ddof=1); NaN when n < 2
    n: int


def mean_ci95(values: Iterable[float]) -> MeanCI:
    """Mean +- 95% CI half-width over seeds/runs (Student t, n-1 df); NaNs are dropped. Report >=3 seeds."""
    v = np.asarray(list(values), dtype=float)
    v = v[~np.isnan(v)]
    n = int(v.size)
    if n == 0:
        return MeanCI(math.nan, math.nan, math.nan, 0)
    if n == 1:
        return MeanCI(float(v[0]), math.nan, math.nan, 1)
    sd = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return MeanCI(float(v.mean()), half, sd, n)


def format_mean_ci(mc: MeanCI, digits: int = 3) -> str:
    if mc.n == 0:
        return "-"
    if mc.n == 1 or math.isnan(mc.ci95):
        return f"{mc.mean:.{digits}f} (n=1, no CI)"
    return f"{mc.mean:.{digits}f} ± {mc.ci95:.{digits}f}"


# --------------------------------------------------------------------------- I/O + CLI
def load_mask(path: Path) -> np.ndarray:
    """Read a mask file (PNG/TIFF/... via PIL, or .npy); any non-zero value is foreground."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path) != 0
    from PIL import Image  # lazy: PIL only needed for the CLI
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:  # RGB(A) mask -> any colour channel non-zero
        arr = arr[..., :3].max(axis=-1)
    return arr != 0


def _index_dir(d: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(Path(d).iterdir()) if p.suffix.lower() in IMAGE_EXTS}


def read_class_table(path: Path) -> dict[str, str]:
    """CSV with columns image,class (image = file stem or filename) -> {stem: class}."""
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[Path(row["image"]).stem] = str(row["class"])
    return out


def evaluate_dirs(pred_dir: Path, gt_dir: Path, class_table: Mapping[str, str] | None = None,
                  tol: float = 2.0) -> list[dict]:
    """Evaluate every GT mask in `gt_dir` against the same-stem prediction in `pred_dir`."""
    preds, gts = _index_dir(pred_dir), _index_dir(gt_dir)
    missing = sorted(set(gts) - set(preds))
    if missing:
        raise FileNotFoundError(f"{len(missing)} GT masks have no prediction, e.g. {missing[:5]}")
    records = []
    for stem, gpath in gts.items():
        m = segmentation_metrics(load_mask(preds[stem]), load_mask(gpath), tol=tol)
        m["image"] = stem
        m["cls"] = class_table.get(stem, "all") if class_table else "all"
        records.append(m)
    return records


def write_run_row(out_csv: Path, tags: Mapping[str, object], agg: dict,
                  metrics: Sequence[str] = METRIC_NAMES) -> dict:
    """Append one run row: tags + n_images + <m>_macro (main classes) + <m>_macro_all (all defect classes) +
    <m>_micro + fpr_clean/n_clean + n_cls<c> + <m>_cls<c>; header written if the file is new."""
    out_csv = Path(out_csv)
    row: dict[str, object] = dict(tags)
    row["n_images"] = int(sum(agg["n_per_class"].values()))
    row["macro_classes"] = "+".join(agg.get("macro_classes", []))
    for m in metrics:
        row[f"{m}_macro"] = agg["macro"][m]
        row[f"{m}_macro_all"] = agg["macro_all"][m]
        row[f"{m}_micro"] = agg["micro"][m]
    row["fpr_clean"] = agg["fpr_clean"]
    row["n_clean"] = agg["n_clean"]
    for c in sorted(agg["per_class"], key=str):
        row[f"n_cls{c}"] = agg["n_per_class"][c]
        for m in metrics:
            row[f"{m}_cls{c}"] = agg["per_class"][c][m]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not out_csv.exists() or out_csv.stat().st_size == 0
    if not new:
        with open(out_csv, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if set(header) != set(row.keys()):    # schema changed (new tag column): rewrite with the union, old rows get ""
            with open(out_csv, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
            fields = header + [k for k in row if k not in header]
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, restval="")
                w.writeheader(); w.writerows(old)
            with open(out_csv, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fields, restval="").writerow(row)
            return row
        fields = header
    else:
        fields = list(row.keys())
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True, help="directory of predicted binary masks")
    ap.add_argument("--gt", type=Path, required=True, help="directory of ground-truth binary masks")
    ap.add_argument("--classes", type=Path, help="CSV image,class with each image's defect class (per-class report)")
    ap.add_argument("--tol", type=float, default=2.0, help="BF1 boundary tolerance in px (default 2)")
    ap.add_argument("--out", type=Path, default=Path("results/raw_csv/segmentation.csv"),
                    help="run-level CSV to append to")
    ap.add_argument("--per-image-csv", type=Path, help="optional CSV with one row per image")
    ap.add_argument("--macro-classes", nargs="*", default=list(MAIN_MACRO_CLASSES),
                    help="classes averaged in the main-table macro (default 1 3 4); macro_all covers every defect class")
    ap.add_argument("--clean-classes", nargs="*", default=list(CLEAN_CLASSES),
                    help="defect-free classes (default 6): excluded from region metrics, reported as fpr_clean")
    for tag in ("seed", "backbone", "adapt", "shot", "run_id"):
        ap.add_argument(f"--{tag}", default="", help=f"run tag written to the CSV row ({tag})")
    args = ap.parse_args(argv)

    classes = read_class_table(args.classes) if args.classes else None
    records = evaluate_dirs(args.pred, args.gt, classes, tol=args.tol)
    agg = aggregate_by_class(records, macro_classes=args.macro_classes, clean_classes=args.clean_classes)
    tags = {k: getattr(args, k) for k in ("run_id", "seed", "backbone", "adapt", "shot")}
    tags["bf1_tol_px"] = args.tol
    row = write_run_row(args.out, tags, agg)
    if args.per_image_csv:
        args.per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
    print(f"{row['n_images']} images -> {args.out}  (macro over {row['macro_classes'] or 'all defect classes'};"
          f" fpr_clean {agg['fpr_clean']:.4f} on {agg['n_clean']} clean images)")
    for m in METRIC_NAMES:
        per_cls = "  ".join(f"cls{c} {agg['per_class'][c][m]:.4f}" for c in sorted(agg["per_class"], key=str))
        print(f"  {m:5s} macro {agg['macro'][m]:.4f}  macro_all {agg['macro_all'][m]:.4f}  micro {agg['micro'][m]:.4f}  {per_cls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
