"""Unit tests for data/make_splits.py on a synthetic index (no dataset needed).

Synthetic Carinthia-like index: 6 classes, strongly imbalanced, sizes 500/300/150/100/60/20 (+ a 3-image class
for the short-class path) -> only c1..c4 are eligible as the "unknown" class (>= 100 images).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import make_splits as ms  # noqa: E402

SIZES = {"c1": 500, "c2": 300, "c3": 150, "c4": 100, "c5": 60, "c6": 20, "c7": 3}


def synthetic_index(sizes=SIZES) -> list[dict]:
    rows = []
    for c, n in sizes.items():
        rows += [{"image": f"{c}/img_{i:04d}", "cls": c} for i in range(n)]
    return sorted(rows, key=lambda r: r["image"])


ROWS = synthetic_index()
IDS = {r["image"] for r in ROWS}


def ids(rows):
    return [r["image"] for r in rows]


# --------------------------------------------------------------------------- counts / partition
def test_split_counts_rounding():
    assert ms.split_counts(20) == {"train": 14, "val": 2, "test": 4}
    assert ms.split_counts(60) == {"train": 42, "val": 6, "test": 12}
    assert ms.split_counts(3) == {"train": 2, "val": 0, "test": 1}     # 0.3 -> 0, 0.6 -> 1, remainder 2
    assert ms.split_counts(5) == {"train": 3, "val": 1, "test": 1}     # half-up: 0.5 -> 1
    assert ms.split_counts(1) == {"train": 1, "val": 0, "test": 0}
    for n in range(0, 200):
        assert sum(ms.split_counts(n).values()) == n


def test_stratified_split_is_a_partition_with_per_class_counts():
    s = ms.stratified_split(ROWS, seed=0)
    all_ids = ids(s["train"]) + ids(s["val"]) + ids(s["test"])
    assert len(all_ids) == len(set(all_ids)) == len(ROWS)          # no duplicates, nothing lost
    assert set(all_ids) == IDS
    for c, n in SIZES.items():
        want = ms.split_counts(n)
        for part in ("train", "val", "test"):
            assert sum(1 for r in s[part] if r["cls"] == c) == want[part], (c, part)


def test_random_split_partition_and_total_counts():
    s = ms.random_split(ROWS, seed=0)
    assert sum(len(v) for v in s.values()) == len(ROWS)
    assert len(s["test"]) == ms.split_counts(len(ROWS))["test"]
    assert set(ids(s["train"]) + ids(s["val"]) + ids(s["test"])) == IDS


def test_determinism_and_seed_sensitivity():
    a0, a0b, a1 = ms.stratified_split(ROWS, 0), ms.stratified_split(ROWS, 0), ms.stratified_split(ROWS, 1)
    assert ids(a0["train"]) == ids(a0b["train"]) and ids(a0["test"]) == ids(a0b["test"])
    assert set(ids(a0["test"])) != set(ids(a1["test"]))
    # input order must not matter: a shuffled copy of the index gives the same split
    shuffled = list(reversed(ROWS))
    assert ids(ms.stratified_split(shuffled, 0)["test"]) == ids(a0["test"])


# --------------------------------------------------------------------------- split B (leave one class out)
def test_eligible_unknown_classes_threshold():
    assert ms.eligible_unknown_classes(ROWS, 100) == ["c1", "c2", "c3", "c4"]
    assert ms.eligible_unknown_classes(ROWS, 10) == ["c1", "c2", "c3", "c4", "c5", "c6"]


def test_leave_one_class_out_structure():
    b = ms.leave_one_class_out(ROWS, "c3", seed=0)
    assert len(b["test_unknown"]) == SIZES["c3"] and {r["cls"] for r in b["test_unknown"]} == {"c3"}
    known = b["train"] + b["val"] + b["test_known"]
    assert all(r["cls"] != "c3" for r in known)
    assert len(known) == len(ROWS) - SIZES["c3"]
    assert {r["cls"] for r in b["train"]} == set(SIZES) - {"c3"}      # every known class trains
    all_ids = ids(known) + ids(b["test_unknown"])
    assert len(all_ids) == len(set(all_ids)) == len(ROWS)
    with pytest.raises(ValueError):
        ms.leave_one_class_out(ROWS, "nope", seed=0)


# --------------------------------------------------------------------------- k-shot
def test_kshot_sizes_nesting_and_seeds():
    train = ms.stratified_split(ROWS, 0)["train"]
    avail = {c: len(v) for c, v in ms.group_by_class(train).items()}
    assert avail["c7"] == 2                                             # short class: only 2 train images
    k1, k4, k10 = (ms.sample_kshot(train, k, seed=0) for k in (1, 4, 10))
    for c in SIZES:
        assert len(k1[c]) == min(1, avail[c]) and len(k4[c]) == min(4, avail[c]) and len(k10[c]) == min(10, avail[c])
        assert set(ids(k1[c])) <= set(ids(k4[c])) <= set(ids(k10[c]))  # nested for the same sampling seed
        assert set(ids(k10[c])) <= set(ids(train))                      # drawn from train only
    other = ms.sample_kshot(train, 10, seed=1)
    assert any(set(ids(other[c])) != set(ids(k10[c])) for c in ("c1", "c2", "c3"))


def test_build_kshot_json_shape():
    a = ms.build_A(ROWS, 0, True, "synthetic", "mem", "sha")
    ks = ms.build_kshot(a)
    assert ks["ks"] == [1, 4, 10] and ks["sample_seeds"] == [0, 1, 2] and ks["nested"] is True
    assert ks["full"] == {"source": "A_seed0.json", "part": "train", "n": len(a["train"])}
    assert len(ks["shots"]["10"]["2"]["c1"]) == 10
    assert ks["short_classes"]["4"]["0"] == {"c7": 2} and ks["short_classes"]["10"]["1"] == {"c7": 2}
    assert "1" not in ks["short_classes"]                                # every class has >= 1 train image


# --------------------------------------------------------------------------- full build + files
def test_build_all_writes_expected_files(tmp_path):
    paths = ms.build_all(ROWS, tmp_path, "synthetic", "mem", "sha")
    names = sorted(p.name for p in paths)
    assert names == sorted(
        [f"A_seed{s}.json" for s in (0, 1, 2)] + [f"kshot_A_seed{s}.json" for s in (0, 1, 2)]
        + [f"C_seed{s}.json" for s in (0, 1, 2)] + [f"B_unknown-c{i}_seed0.json" for i in (1, 2, 3, 4)])
    a0 = json.loads((tmp_path / "A_seed0.json").read_text(encoding="utf-8"))
    assert a0["split"] == "A" and a0["seed"] == 0 and a0["stratified"] is True
    assert a0["counts"]["test"]["c6"] == 4 and a0["counts"]["train"]["c1"] == 350
    assert sum(a0["counts"]["train"].values()) == len(a0["train"])
    c0 = json.loads((tmp_path / "C_seed0.json").read_text(encoding="utf-8"))
    assert c0["test_images"] == [r["image"] for r in a0["test"]]
    assert c0["grid"]["poisson_lambda"] == [7, 15, 30, 60, 120, 250, 500, 915]
    assert c0["grid"]["contrast_percent"] == [100, 75, 50, 35, 25]
    assert c0["lambda_definition"] == ms.LAMBDA_DEFINITION and c0["lambda_reference"] == "unit"
    assert c0["lambda_mean_column"] == "lambda_mean"
    b = json.loads((tmp_path / "B_unknown-c4_seed0.json").read_text(encoding="utf-8"))
    assert b["unknown_cls"] == "c4" and len(b["test_unknown"]) == 100 and "c4" not in b["counts"]["train"]
    # regenerating gives byte-identical content except the timestamp
    again = ms.build_all(ROWS, tmp_path / "again", "synthetic", "mem", "sha")
    a0b = json.loads((tmp_path / "again" / "A_seed0.json").read_text(encoding="utf-8"))
    a0.pop("generated_utc"); a0b.pop("generated_utc")
    assert a0 == a0b


def test_index_from_class_dirs_and_csv_roundtrip(tmp_path):
    for c, n in (("scratch", 3), ("particle", 2)):
        (tmp_path / "root" / c).mkdir(parents=True)
        for i in range(n):
            (tmp_path / "root" / c / f"im{i}.png").write_bytes(b"x")
    (tmp_path / "root" / "_archive").mkdir()
    (tmp_path / "root" / "_archive" / "data.zip").write_bytes(b"x")       # ignored
    rows = ms.index_from_class_dirs(tmp_path / "root")
    assert [r["image"] for r in rows] == ["particle/im0", "particle/im1", "scratch/im0", "scratch/im1", "scratch/im2"]
    csv_path = tmp_path / "index.csv"
    ms.write_index(rows, csv_path)
    back = ms.read_index(csv_path)
    assert back == rows
    rows.append({"image": "scratch/im0", "cls": "scratch"})
    ms.write_index(rows, csv_path)
    with pytest.raises(ValueError):
        ms.read_index(csv_path)                                           # duplicate id rejected


def test_cli_without_index_exits_2(tmp_path):
    assert ms.main(["--index", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "splits")]) == 2
    (tmp_path / "root" / "a").mkdir(parents=True)
    (tmp_path / "root" / "a" / "x.png").write_bytes(b"x")
    rc = ms.main(["--from-class-dirs", str(tmp_path / "root"), "--write-index", str(tmp_path / "idx.csv"),
                  "--out", str(tmp_path / "splits"), "--seeds", "0", "--min-class-size", "1"])
    assert rc == 0 and (tmp_path / "splits" / "A_seed0.json").is_file() and (tmp_path / "idx.csv").is_file()
    assert (tmp_path / "splits" / "B_unknown-a_seed0.json").is_file() is False   # single class cannot be left out
