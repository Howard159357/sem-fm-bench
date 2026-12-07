"""Unit tests for eval.py. Every expected value is derived by hand in the comments.

Geometry used throughout (10x10 image, row/col indices 0-9):
    GT      4x4 square, rows 3-6, cols 3-6            -> 16 px; boundary = 4 top + 4 bottom + 2 left + 2 right = 12 px
    SHIFT1  same square shifted right by 1 (cols 4-7)
    SHIFT3  same square shifted right by 3 (cols 6-9)
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import eval as ev


def square(h=10, w=10, r0=3, r1=7, c0=3, c1=7) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


GT = square()
SHIFT1 = square(c0=4, c1=8)
SHIFT3 = square(c0=6, c1=10)
EMPTY = np.zeros((10, 10), dtype=bool)


# --------------------------------------------------------------------------- IoU / Dice
def test_iou_dice_hand_case():
    # pred: rows 0-1 x cols 0-2 (6 px); gt: rows 0-2 x cols 0-1 (6 px); overlap rows 0-1 x cols 0-1 = 4 px
    pred = np.zeros((5, 5), bool); pred[0:2, 0:3] = True
    gt = np.zeros((5, 5), bool); gt[0:3, 0:2] = True
    assert ev.iou(pred, gt) == pytest.approx(4 / 8)          # union = 6 + 6 - 4 = 8
    assert ev.dice(pred, gt) == pytest.approx(2 * 4 / 12)    # 2*4 / (6 + 6)


def test_iou_dice_shifted_squares():
    # SHIFT1: overlap 4 rows x 3 cols = 12; union 16+16-12 = 20
    assert ev.iou(SHIFT1, GT) == pytest.approx(12 / 20)
    assert ev.dice(SHIFT1, GT) == pytest.approx(24 / 32)
    # SHIFT3: overlap only col 6 -> 4 px; union 28
    assert ev.iou(SHIFT3, GT) == pytest.approx(4 / 28)
    assert ev.dice(SHIFT3, GT) == pytest.approx(8 / 32)


def test_iou_dice_edge_conventions():
    assert ev.iou(GT, GT) == 1.0 and ev.dice(GT, GT) == 1.0
    far = square(r0=0, r1=2, c0=8, c1=10)                    # disjoint from GT
    assert ev.iou(far, GT) == 0.0 and ev.dice(far, GT) == 0.0
    assert ev.iou(EMPTY, GT) == 0.0 and ev.dice(EMPTY, GT) == 0.0   # missed everything
    assert ev.iou(EMPTY, EMPTY) == 1.0 and ev.dice(EMPTY, EMPTY) == 1.0   # default convention
    assert math.isnan(ev.iou(EMPTY, EMPTY, empty_value=math.nan))


# --------------------------------------------------------------------------- boundary extraction
def test_boundary_pixel_counts():
    assert ev.boundary(GT).sum() == 12                       # 4x4 square: 16 - 4 interior
    assert ev.boundary(square(r0=3, r1=6, c0=3, c1=6)).sum() == 8   # 3x3 square: 9 - 1 interior
    assert ev.boundary(square(r0=4, r1=5, c0=4, c1=5)).sum() == 1   # single pixel
    assert ev.boundary(np.ones((10, 10), bool)).sum() == 36  # image border counts as background: 10*4 - 4
    assert ev.boundary(EMPTY).sum() == 0
    # boundary pixels are a subset of the mask and the interior is excluded
    b = ev.boundary(GT)
    assert not b[4:6, 4:6].any() and (b & ~GT).sum() == 0


# --------------------------------------------------------------------------- BF1@tol
def test_bf1_identical_and_small_shift():
    assert ev.bf1(GT, GT) == 1.0
    # every boundary pixel of SHIFT1 is within 1 px of a GT boundary pixel and vice versa
    assert ev.bf1(SHIFT1, GT, tol=2) == pytest.approx(1.0)
    assert ev.bf1(SHIFT1, GT, tol=1) == pytest.approx(1.0)


def test_bf1_shift3_hand_case():
    # GT boundary -> nearest SHIFT3 boundary distances:
    #   top/bottom rows (cols 3,4,5,6): 3, 2, 1, 0        left col (rows 4,5): 3, 3     right col (rows 4,5): 0, 0
    # SHIFT3 boundary -> nearest GT boundary distances (mirror image): same multiset.
    # tol=2: matched 8 of 12 on each side -> P = R = 2/3 -> F1 = 2/3
    f1, p, r = ev.bf1_pr(SHIFT3, GT, tol=2)
    assert (f1, p, r) == pytest.approx((2 / 3, 8 / 12, 8 / 12))
    # tol=1: matched 6 of 12 -> 0.5 ; tol=3: everything matched -> 1.0
    assert ev.bf1(SHIFT3, GT, tol=1) == pytest.approx(0.5)
    assert ev.bf1(SHIFT3, GT, tol=3) == pytest.approx(1.0)


def test_bf1_edge_conventions():
    far = square(r0=0, r1=2, c0=8, c1=10)
    assert ev.bf1(far, GT, tol=2) == 0.0                     # nearest boundaries are > 2 px apart
    assert ev.bf1(EMPTY, EMPTY) == 1.0
    assert ev.bf1(EMPTY, GT) == 0.0 and ev.bf1(GT, EMPTY) == 0.0


# --------------------------------------------------------------------------- ASSD
def test_assd_hand_cases():
    assert ev.assd(GT, GT) == 0.0
    # SHIFT1: each side has six boundary pixels at distance 1 and six at distance 0 -> (6 + 6) / 24 = 0.5
    assert ev.assd(SHIFT1, GT) == pytest.approx(0.5)
    # SHIFT3: per side sum = (3+2+1+0)*2 + 3+3 + 0+0 = 18 -> (18 + 18) / 24 = 1.5
    assert ev.assd(SHIFT3, GT) == pytest.approx(1.5)


def test_assd_symmetry_and_empties():
    a, b = square(r0=1, r1=5, c0=1, c1=4), square(r0=2, r1=9, c0=3, c1=8)
    assert ev.assd(a, b) == pytest.approx(ev.assd(b, a))
    assert ev.assd(EMPTY, EMPTY) == 0.0
    assert math.isnan(ev.assd(EMPTY, GT)) and math.isnan(ev.assd(GT, EMPTY))
    assert ev.assd(EMPTY, GT, assd_empty=50.0) == 50.0


# --------------------------------------------------------------------------- bundles / aggregation
def test_segmentation_metrics_bundle():
    m = ev.segmentation_metrics(SHIFT1, GT, tol=2)
    assert m["iou"] == pytest.approx(0.6) and m["dice"] == pytest.approx(0.75)
    assert m["bf1"] == 1.0 and m["bf1_precision"] == 1.0 and m["bf1_recall"] == 1.0
    assert m["assd"] == pytest.approx(0.5)


def test_per_class_metrics_and_macro():
    gt = np.zeros((10, 10), np.int64); pred = np.zeros((10, 10), np.int64)
    gt[0:2, 0:2] = 1; pred[0:2, 0:2] = 1                     # class 1 perfect
    gt[GT] = 2; pred[SHIFT1] = 2                             # class 2 = shifted square
    res = ev.per_class_metrics(pred, gt, classes=[1, 2, 3])
    pc = res["per_class"]
    assert pc[1]["iou"] == 1.0 and pc[1]["assd"] == 0.0
    assert pc[2]["iou"] == pytest.approx(0.6) and pc[2]["dice"] == pytest.approx(0.75)
    assert pc[2]["bf1"] == 1.0 and pc[2]["assd"] == pytest.approx(0.5)
    assert math.isnan(pc[3]["iou"])                          # absent in both -> NaN, excluded from macro
    assert res["macro"]["iou"] == pytest.approx((1.0 + 0.6) / 2)
    assert res["macro"]["dice"] == pytest.approx((1.0 + 0.75) / 2)
    assert res["macro"]["assd"] == pytest.approx(0.25)
    # ignore_index removes GT pixels from both masks: knock out one class-1 pixel -> still a perfect 3-px match
    gt2 = gt.copy(); gt2[0, 0] = 255
    res2 = ev.per_class_metrics(pred, gt2, classes=[1], ignore_index=255)
    assert res2["per_class"][1]["iou"] == 1.0


def test_aggregate_by_class_macro_vs_micro():
    recs = [
        {"cls": "A", "iou": 0.2, "dice": 0.3, "bf1": 0.1, "assd": 2.0},
        {"cls": "A", "iou": 0.4, "dice": 0.5, "bf1": 0.3, "assd": math.nan},   # NaN ASSD (empty pred) is skipped
        {"cls": "B", "iou": 0.9, "dice": 0.9, "bf1": 0.9, "assd": 1.0},
    ]
    agg = ev.aggregate_by_class(recs)
    assert agg["n_per_class"] == {"A": 2, "B": 1}
    assert agg["per_class"]["A"]["iou"] == pytest.approx(0.3)
    assert agg["per_class"]["A"]["assd"] == pytest.approx(2.0)
    assert agg["macro"]["iou"] == pytest.approx((0.3 + 0.9) / 2)    # mean over classes
    assert agg["macro"] == agg["macro_all"]                           # no macro_classes given -> same thing
    assert agg["micro"]["iou"] == pytest.approx((0.2 + 0.4 + 0.9) / 3)  # mean over images
    assert agg["macro"]["assd"] == pytest.approx(1.5)
    assert math.isnan(agg["fpr_clean"]) and agg["n_clean"] == 0


def test_aggregate_main_macro_and_clean_class_fpr():
    # Carinthia-like: classes 1,3,4 in the main macro; 2 and 5 only in macro_all; 6 = clean (empty GT)
    base = {"dice": 0.0, "bf1": 0.0, "assd": 0.0, "pred_area": 5, "gt_area": 10}
    recs = [{"cls": "1", "iou": 0.5, **base}, {"cls": "3", "iou": 0.7, **base}, {"cls": "4", "iou": 0.9, **base},
            {"cls": "2", "iou": 0.1, **base}, {"cls": "5", "iou": 0.3, **base},
            # three clean images: two with a false-positive pixel, one correctly empty
            {"cls": "6", "iou": 0.0, **{**base, "pred_area": 3, "gt_area": 0}},
            {"cls": "6", "iou": 0.0, **{**base, "pred_area": 1, "gt_area": 0}},
            {"cls": "6", "iou": 1.0, **{**base, "pred_area": 0, "gt_area": 0}}]
    agg = ev.aggregate_by_class(recs, macro_classes=ev.MAIN_MACRO_CLASSES, clean_classes=ev.CLEAN_CLASSES)
    assert agg["macro_classes"] == ["1", "3", "4"] and agg["macro"]["iou"] == pytest.approx((0.5 + 0.7 + 0.9) / 3)
    assert sorted(agg["macro_all_classes"]) == ["1", "2", "3", "4", "5"]
    assert agg["macro_all"]["iou"] == pytest.approx((0.5 + 0.7 + 0.9 + 0.1 + 0.3) / 5)
    assert agg["micro"]["iou"] == pytest.approx((0.5 + 0.7 + 0.9 + 0.1 + 0.3) / 5)   # clean images excluded
    assert agg["fpr_clean"] == pytest.approx(2 / 3) and agg["n_clean"] == 3
    assert "6" in agg["per_class"] and agg["n_per_class"]["6"] == 3                # still listed per class


def test_mean_ci95_hand_case():
    # values 1,2,3: mean 2, sample std 1, t(0.975, df=2) = 4.3027 -> half-width = 4.3027 / sqrt(3) = 2.4841
    mc = ev.mean_ci95([1.0, 2.0, 3.0])
    assert mc.n == 3 and mc.mean == pytest.approx(2.0) and mc.std == pytest.approx(1.0)
    assert mc.ci95 == pytest.approx(2.4841, abs=1e-3)
    assert ev.format_mean_ci(mc) == "2.000 ± 2.484"
    one = ev.mean_ci95([5.0])
    assert one.n == 1 and one.mean == 5.0 and math.isnan(one.ci95)
    assert ev.format_mean_ci(one) == "5.000 (n=1, no CI)"
    assert ev.mean_ci95([]).n == 0
    assert ev.mean_ci95([1.0, math.nan, 3.0]).n == 2          # NaNs dropped


# --------------------------------------------------------------------------- input handling
class _FakeTensor:
    """Mimics the torch tensor API used by eval (detach().cpu().numpy())."""

    def __init__(self, a):
        self._a = np.asarray(a)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._a


def test_input_types_and_shapes():
    assert ev.iou(GT.tolist(), GT) == 1.0                          # list input
    assert ev.iou((GT * 255).astype(np.uint8), GT) == 1.0           # 0/255 uint8 -> non-zero is foreground
    assert ev.iou(_FakeTensor(GT), GT) == 1.0                       # torch-like tensor
    assert ev.iou(GT[None], GT[..., None]) == 1.0                   # (1,H,W) and (H,W,1) singleton channels
    assert ev.binarize(np.array([[0.2, 0.7]]), 0.5).tolist() == [[False, True]]
    with pytest.raises(ValueError):
        ev.iou(GT, GT[:5])                                          # shape mismatch
    with pytest.raises(ValueError):
        ev.iou(np.zeros((10, 10, 3), bool), GT)                     # 3-channel mask is ambiguous


# --------------------------------------------------------------------------- CLI round trip + table generation
def test_cli_roundtrip_and_tables(tmp_path):
    from PIL import Image

    pred_dir, gt_dir = tmp_path / "pred", tmp_path / "gt"
    pred_dir.mkdir(); gt_dir.mkdir()
    cases = {"img_a": (GT, GT, "c1"), "img_b": (SHIFT1, GT, "c2"), "img_c": (SHIFT3, GT, "c2")}
    for stem, (p, g, _) in cases.items():
        Image.fromarray((p * 255).astype(np.uint8)).save(pred_dir / f"{stem}.png")
        Image.fromarray((g * 255).astype(np.uint8)).save(gt_dir / f"{stem}.png")
    cls_csv = tmp_path / "classes.csv"
    cls_csv.write_text("image,class\n" + "".join(f"{s}.png,{c}\n" for s, (_, _, c) in cases.items()), encoding="utf-8")
    raw = tmp_path / "raw_csv"
    out_csv = raw / "segmentation.csv"
    for seed in (0, 1, 2):
        rc = ev.main(["--pred", str(pred_dir), "--gt", str(gt_dir), "--classes", str(cls_csv), "--out", str(out_csv),
                      "--seed", str(seed), "--backbone", "resnet50", "--adapt", "full_ft", "--shot", "full",
                      "--macro-classes", "c1", "--clean-classes"])
        assert rc == 0

    import csv
    rows = list(csv.DictReader(open(out_csv, newline="", encoding="utf-8")))
    assert len(rows) == 3 and rows[0]["n_images"] == "3" and rows[0]["macro_classes"] == "c1"
    # class c1: iou 1.0 ; class c2: mean(0.6, 1/7) ; macro (c1 only) = 1.0 ; macro_all = mean of both ; micro over 3
    c2 = (0.6 + 4 / 28) / 2
    assert float(rows[0]["iou_clsc1"]) == pytest.approx(1.0)
    assert float(rows[0]["iou_clsc2"]) == pytest.approx(c2)
    assert float(rows[0]["iou_macro"]) == pytest.approx(1.0)
    assert float(rows[0]["iou_macro_all"]) == pytest.approx((1.0 + c2) / 2)
    assert float(rows[0]["iou_micro"]) == pytest.approx((1.0 + 0.6 + 4 / 28) / 3)
    assert float(rows[0]["assd_clsc2"]) == pytest.approx((0.5 + 1.5) / 2)
    assert rows[0]["fpr_clean"] == "nan" and rows[0]["n_clean"] == "0"

    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "results"))
    import make_tables

    md = make_tables.render(raw)
    assert "## segmentation.csv" in md and "resnet50 | full_ft | full | c1 | 3 |" in md   # macro_classes is a key col
    assert "| n_clsc2 |" in md and "| 1 |" in md                                       # per-class n shown as an integer
    assert "1.000 ± 0.000" in md                                   # identical seeds -> zero CI half-width


def test_write_run_row_aligns_to_existing_header(tmp_path):
    """Schema guard: rows are written by HEADER order, never positionally; a row missing
    columns gets "" in them, a row with new columns rewrites the file with the union so old rows stay aligned."""
    import csv

    base = {"dice": 0.5, "bf1": 0.5, "assd": 1.0, "pred_area": 10, "gt_area": 10}
    recs = [{"cls": "1", "iou": 0.5, **base}, {"cls": "3", "iou": 0.7, **base}]
    agg = ev.aggregate_by_class(recs, macro_classes=("1", "3"), clean_classes=())
    out = tmp_path / "seg.csv"
    ev.write_run_row(out, {"run_id": "a", "seed": 0, "backbone": "x", "shot": "full", "select_rule": "val_best"}, agg)
    # 1) a writer that does not know `select_rule` (older code / different order): must not shift columns
    ev.write_run_row(out, {"run_id": "b", "shot": "full", "backbone": "y", "seed": 1}, agg)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    hdr = list(rows[0].keys())
    assert rows[1]["backbone"] == "y" and rows[1]["seed"] == "1" and rows[1]["select_rule"] == ""
    assert rows[1]["iou_macro"] == rows[0]["iou_macro"]
    # 2) a writer with a NEW column: file rewritten with the union, old rows padded, nothing shifted
    ev.write_run_row(out, {"run_id": "c", "seed": 2, "backbone": "z", "shot": "4", "select_rule": "last", "shot_seed": 2}, agg)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    hdr2 = list(rows[0].keys())
    assert hdr2[: len(hdr)] == hdr and hdr2[-1] == "shot_seed"
    assert [r["shot_seed"] for r in rows] == ["", "", "2"] and rows[2]["select_rule"] == "last"
    assert all(len(r) == len(hdr2) and None not in r for r in rows)   # DictReader puts extras under None
    with open(out, newline="", encoding="utf-8") as f:
        assert {len(line) for line in csv.reader(f)} == {len(hdr2)}


def test_placeholder_rows_are_never_summarised(tmp_path):
    """STOP placeholder rows in a CSV are refused by the summarisers."""
    import make_tables

    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "x.csv").write_text("run_id,seed,backbone,adapt,shot,iou_macro,placeholder\nr,0,b,a,full,0.5,true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder rows are STOP markers, not results"):
        make_tables.render(raw)
