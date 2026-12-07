"""data/make_splits.py — fixed-seed splits for SEM-FM-Bench -> data/splits/*.json

Input: an index CSV (default data/index_carinthia_s.csv) with columns
    image   unique image id / file stem
    cls     defect class label (string or int; kept as string)
    [mask]  optional mask path, carried through untouched
Before the dataset is downloaded the index does not exist; afterwards build it with
    python data/make_splits.py --from-class-dirs <ROOT with ROOT/<cls>/<image>.*> --write-index data/index_carinthia_s.csv
or write it from data/inspect_dataset.py once the real layout is known.

Outputs (deterministic for a given seed: rows are sorted by image id before shuffling):
    A_seed{s}.json              random 70/10/20 split, stratified per class (--no-stratify for plain random), seeds 0,1,2
    B_unknown-{c}_seed{s}.json  leave-one-class-out (open world): class c is the unknown class -> all its images go
                                to test_unknown; the other classes are split 70/10/20 -> train / val / test_known.
                                Only classes with >= --min-class-size (100) images get a round.
    kshot_A_seed{s}.json        k in {1,4,10} images per class drawn from A_seed{s}.train, 3 sampling seeds (0,1,2);
                                samples are NESTED (k=1 subset of k=4 subset of k=10 for the same sampling seed);
                                "full" = the whole A train split. Classes with < k train images contribute all of them
                                and are listed under "short_classes".
    C_seed{s}.json              noise-degradation protocol: A_seed{s}.test image ids + the noise grid values
                                (Poisson lambda x contrast %). The lambda definition and reference follow the
                                shared RoughBench definition (LAMBDA_DEFINITION).

    python data/make_splits.py --index data/index_carinthia_s.csv --out data/splits --dataset carinthia-s
Images listed in data/annotation_anomalies.csv (audit log of bad masks) are dropped from every split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
A_SEEDS: tuple[int, ...] = (0, 1, 2)
KSHOTS: tuple[int, ...] = (1, 4, 10)
KSHOT_SEEDS: tuple[int, ...] = (0, 1, 2)
MIN_CLASS_SIZE = 100
# Split C has TWO noise axes:
# (1) SEM-FM-Bench's own degradation of Carinthia test images uses RoughBench's physical axis: lambda = expected electrons per pixel
#     where the sidewall bright-band peak intensity is 1.0 (roughbench add_noise(clean, lam, reference="unit"));
#     LARGER lambda = CLEANER. Per-image mean conversion is reported in the CSV column `lambda_mean`.
# (2) NIST mds2-3838 images come with their own 27-level `noise` index x 21 contrast levels; there LARGER = NOISIER
#     (measured: set1 contrast 100 background std 22.5 at noise 7 -> 125.6 at noise 915; data/DATASET.md).
# The two axes are NOT interchangeable (opposite direction, no parameter mapping); curves are aligned on MEASURED
# SNR (shared snr() implementation with RoughBench, aligned to NIST's SNR5 where possible). The earlier note that the NIST
# noise parameter equals ARTIMAGEN ppu / our lambda was wrong and is withdrawn.
POISSON_LAMBDA: tuple[int, ...] = (7, 15, 30, 60, 120, 250, 500, 915)   # RoughBench axis, electrons/pixel
CONTRAST_PERCENT: tuple[int, ...] = (100, 75, 50, 35, 25)
NIST_NOISE_LEVELS: tuple[int, ...] = (7, 9, 11, 13, 16, 19, 23, 28, 34, 41, 49, 59, 71, 85, 102, 123, 147, 177, 212, 255,
                                      306, 368, 441, 529, 635, 763, 915)   # NIST native index, larger = noisier
NIST_CONTRAST_PERCENT: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 19, 23, 27, 33, 40, 48, 57, 69, 83, 100)
NIST_SETS_USED: tuple[str, ...] = ("set1", "set2", "set3", "set4", "set5", "set6")   # set4: mask file corrected in v1.2
LAMBDA_DEFINITION = ("expected electrons per pixel at sidewall bright-band peak intensity = 1.0 "
                     "(RoughBench reference='unit'); larger = cleaner. NOT the NIST noise index (larger = noisier).")
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

Row = dict  # {"image": str, "cls": str, ["mask": str]}


# --------------------------------------------------------------------------- index I/O
def read_index(path: Path) -> list[Row]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    for r in rows:
        if "image" not in r or "cls" not in r:
            raise ValueError(f"{path}: index needs columns image, cls (got {list(r)})")
        r["cls"] = str(r["cls"])
    ids = [r["image"] for r in rows]
    dup = [k for k, n in Counter(ids).items() if n > 1]
    if dup:
        raise ValueError(f"{path}: duplicate image ids, e.g. {dup[:5]}")
    return sorted(rows, key=lambda r: r["image"])


def write_index(rows: Iterable[Row], path: Path) -> None:
    rows = list(rows)
    fields = ["image", "cls"] + (["mask"] if any("mask" in r for r in rows) else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["image"]))


def index_from_class_dirs(root: Path, exts: set[str] = IMG_EXT) -> list[Row]:
    """ROOT/<cls>/<image>.<ext> -> rows (image id = relative path without suffix, '/' separated)."""
    rows = []
    for cls_dir in sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith("_")):
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                rows.append({"image": p.relative_to(root).with_suffix("").as_posix(), "cls": cls_dir.name})
    return rows


def read_exclusions(path: Path | None) -> set[str]:
    """Image ids to drop from every split (data/annotation_anomalies.csv); missing file -> nothing excluded."""
    if path is None or not Path(path).is_file():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image"] for r in csv.DictReader(f) if r.get("image")}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- core split logic
def group_by_class(rows: Iterable[Row]) -> dict[str, list[Row]]:
    g: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        g[str(r["cls"])].append(r)
    return {c: sorted(v, key=lambda r: r["image"]) for c, v in sorted(g.items())}


def split_counts(n: int, fractions: dict[str, float] = FRACTIONS) -> dict[str, int]:
    """Half-up rounding for every split except the first (train), which takes the remainder."""
    names = list(fractions)
    counts = {k: int(n * fractions[k] + 0.5) for k in names[1:]}
    counts[names[0]] = n - sum(counts.values())
    if counts[names[0]] < 0:
        raise ValueError(f"fractions {fractions} over-allocate n={n}")
    return {k: counts[k] for k in names}


def _cut(items: list[Row], counts: dict[str, int]) -> dict[str, list[Row]]:
    out, i = {}, 0
    for k, n in counts.items():
        out[k] = items[i:i + n]
        i += n
    return out


def stratified_split(rows: Iterable[Row], seed: int, fractions: dict[str, float] = FRACTIONS) -> dict[str, list[Row]]:
    """Per-class shuffle (one RNG seeded with `seed`, classes visited in sorted order) then cut by `fractions`."""
    rng = random.Random(seed)
    out: dict[str, list[Row]] = {k: [] for k in fractions}
    for _cls, items in group_by_class(rows).items():
        items = list(items)
        rng.shuffle(items)
        for k, part in _cut(items, split_counts(len(items), fractions)).items():
            out[k].extend(part)
    return out


def random_split(rows: Iterable[Row], seed: int, fractions: dict[str, float] = FRACTIONS) -> dict[str, list[Row]]:
    """Plain (non-stratified) shuffle-and-cut on the whole list."""
    items = sorted(rows, key=lambda r: r["image"])
    random.Random(seed).shuffle(items)
    return _cut(items, split_counts(len(items), fractions))


def leave_one_class_out(rows: Iterable[Row], unknown_cls: str, seed: int,
                        fractions: dict[str, float] = FRACTIONS) -> dict[str, list[Row]]:
    rows = list(rows)
    known = [r for r in rows if str(r["cls"]) != str(unknown_cls)]
    unknown = sorted((r for r in rows if str(r["cls"]) == str(unknown_cls)), key=lambda r: r["image"])
    if not unknown:
        raise ValueError(f"unknown class {unknown_cls!r} has no images")
    s = stratified_split(known, seed, fractions)
    return {"train": s["train"], "val": s["val"], "test_known": s["test"], "test_unknown": unknown}


def eligible_unknown_classes(rows: Iterable[Row], min_class_size: int = MIN_CLASS_SIZE) -> list[str]:
    return [c for c, items in group_by_class(rows).items() if len(items) >= min_class_size]


def sample_kshot(train_rows: Iterable[Row], k: int, seed: int) -> dict[str, list[Row]]:
    """k images per class from the train split. Nested across k for a fixed seed (same shuffle, first k taken)."""
    rng = random.Random(seed)
    out = {}
    for cls, items in group_by_class(train_rows).items():
        items = list(items)
        rng.shuffle(items)
        out[cls] = items[:k]
    return out


# --------------------------------------------------------------------------- json builders
def _ids(rows: Iterable[Row]) -> list[str]:
    return [r["image"] for r in rows]


def _counts(parts: dict[str, list[Row]]) -> dict[str, dict[str, int]]:
    return {k: dict(sorted(Counter(str(r["cls"]) for r in v).items())) for k, v in parts.items()}


def portable_path(p) -> str:
    """Path as stored in the split json: relative to the repo root (POSIX) when inside it, so no local path leaks."""
    p = Path(p).resolve()
    try:
        return p.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        return p.name


def _meta(split: str, seed: int, dataset: str, index_file: str, index_sha: str) -> dict:
    return {"split": split, "seed": seed, "dataset": dataset, "index_file": index_file, "index_sha256": index_sha,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generator": "data/make_splits.py"}


def build_A(rows: list[Row], seed: int, stratify: bool, dataset: str, index_file: str, index_sha: str) -> dict:
    parts = (stratified_split if stratify else random_split)(rows, seed)
    d = _meta("A", seed, dataset, index_file, index_sha)
    d.update({"fractions": FRACTIONS, "stratified": stratify, "counts": _counts(parts)})
    d.update(parts)
    return d


def build_B(rows: list[Row], unknown_cls: str, seed: int, min_class_size: int,
            dataset: str, index_file: str, index_sha: str) -> dict:
    parts = leave_one_class_out(rows, unknown_cls, seed)
    d = _meta("B", seed, dataset, index_file, index_sha)
    d.update({"unknown_cls": str(unknown_cls), "min_class_size": min_class_size, "fractions_known": FRACTIONS,
              "counts": _counts(parts)})
    d.update(parts)
    return d


def build_kshot(a_split: dict, ks: Sequence[int] = KSHOTS, sample_seeds: Sequence[int] = KSHOT_SEEDS) -> dict:
    train = a_split["train"]
    shots: dict[str, dict[str, dict[str, list[str]]]] = {}
    short: dict[str, dict[str, dict[str, int]]] = {}
    avail = {c: len(v) for c, v in group_by_class(train).items()}
    for k in ks:
        shots[str(k)] = {}
        for s in sample_seeds:
            sample = sample_kshot(train, k, s)
            shots[str(k)][str(s)] = {c: _ids(v) for c, v in sample.items()}
            for c, n in avail.items():
                if n < k:
                    short.setdefault(str(k), {}).setdefault(str(s), {})[c] = n
    return {"split": "kshot", "a_seed": a_split["seed"], "dataset": a_split["dataset"],
            "index_file": a_split["index_file"], "index_sha256": a_split["index_sha256"],
            "generated_utc": a_split["generated_utc"], "generator": "data/make_splits.py",
            "ks": list(ks), "sample_seeds": list(sample_seeds), "nested": True,
            "full": {"source": f"A_seed{a_split['seed']}.json", "part": "train", "n": len(train)},
            "train_available_per_class": avail, "short_classes": short, "shots": shots}


def build_C(a_split: dict) -> dict:
    return {"split": "C", "a_seed": a_split["seed"], "dataset": a_split["dataset"],
            "index_file": a_split["index_file"], "index_sha256": a_split["index_sha256"],
            "generated_utc": a_split["generated_utc"], "generator": "data/make_splits.py",
            "source": {"file": f"A_seed{a_split['seed']}.json", "part": "test"},
            "test_images": _ids(a_split["test"]),
            "grid": {"poisson_lambda": list(POISSON_LAMBDA), "contrast_percent": list(CONTRAST_PERCENT)},
            "lambda_definition": LAMBDA_DEFINITION,
            "lambda_param_name": "lam",      # roughbench.gen.noise.add_noise(clean, lam, ..., reference="unit")
            "lambda_reference": "unit",
            "lambda_direction": "larger = cleaner",
            "lambda_mean_column": "lambda_mean",
            "nist_native_grid": {"noise_index": list(NIST_NOISE_LEVELS), "contrast_percent": list(NIST_CONTRAST_PERCENT),
                                 "direction": "larger noise index = noisier", "sets_used": list(NIST_SETS_USED),
                                 "dataset_version": "mds2-3838 v1.2.2 (set4 mask file corrected in v1.2)"},
            "axes_note": "The RoughBench lambda axis and the NIST noise index are different quantities with opposite direction; "
                         "never map one onto the other. Align curves on measured SNR (snr_definition).",
            "snr_definition": {"implementation": "roughbench.snr-1.1 @ RoughBench 1.0.0 (roughbench/snr.py in the RoughBench repo; pip install -e ../roughbench)",
                               "primary": "snr9 = (mean_F - mean_B) / std_B (CNR, ddof=0; alias 'cnr')",
                               "secondary": "snr4 = mean_F / std_B (inverse CV, ddof=0; alias 'invcv'); supplementary only: it "
                                            "does not subtract the background level, so it can rise when the contrast is lowered",
                               "nist_only": "snr5 = mean_F / noise_index (parameter-based; reported for NIST images only)",
                               "foreground": "the BRIGHTER class of the noise-free reference image (roughbench.snr.orient_foreground); "
                                             "NIST mask>0 is foreground in set1/set5 but mask==0 in set2/3/6",
                               "csv_columns": ["snr4", "snr9", "snr5 (NIST only)", "snr_version"],
                               "reference_line": "SNR4 = 5 (Rose criterion), shared with RoughBench bias maps",
                               "geometry_caveat": "SNR4 depends on pattern geometry (RoughBench: same lambda=50 -> SNR4 8.8 isolated line vs 5.9 "
                                                  "dense 40 nm pitch). Cross-dataset comparisons (Dice-vs-SNR figure with NIST overlay) "
                                                  "show SNR9 and SNR4 separately, never on a dual axis. RoughBench geometry study "
                                                  "(19 geometries, same dose): CV of "
                                                  "expected SNR4 = 0.11 / 0.13 / 0.22 at lambda 2 / 10 / 50, SNR9 = 0.20 / 0.23 / 0.31 (SNR9 ~1.5x LESS "
                                                  "stable), linescan SNR 0.022 but lines only. "
                                                  "Captions of cross-dataset / cross-geometry figures (NIST overlay, Rose SNR4 = 5) must state the "
                                                  "+-10-20% geometry error on SNR4 thresholds and that SNR9 is not more stable.",
                               "validation": "RoughBench: all 2835 images of set1-3/5/6 match NIST CSV SNR1-10 (max rel err 8.9e-16); "
                                             "SEM-FM-Bench: tests/test_snr_nist.py"},
            "note": "Parameter names in degrade/ follow RoughBench's function "
                    "signature. degrade/nist_grid.py must read both grids from this file."}


def build_all(rows: list[Row], out_dir: Path, dataset: str, index_file: str, index_sha: str,
              seeds: Sequence[int] = A_SEEDS, stratify: bool = True, min_class_size: int = MIN_CLASS_SIZE,
              ks: Sequence[int] = KSHOTS, kshot_seeds: Sequence[int] = KSHOT_SEEDS,
              b_seeds: Sequence[int] | None = None) -> list[Path]:
    """Write every split json; returns the written paths. b_seeds defaults to the first A seed only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def dump(name: str, obj: dict) -> None:
        p = out_dir / name
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(p)

    for s in seeds:
        a = build_A(rows, s, stratify, dataset, index_file, index_sha)
        dump(f"A_seed{s}.json", a)
        dump(f"kshot_A_seed{s}.json", build_kshot(a, ks, kshot_seeds))
        dump(f"C_seed{s}.json", build_C(a))
    if len(group_by_class(rows)) >= 2:  # leave-one-class-out needs at least one known class
        for s in (b_seeds if b_seeds is not None else seeds[:1]):
            for c in eligible_unknown_classes(rows, min_class_size):
                dump(f"B_unknown-{c}_seed{s}.json",
                     build_B(rows, c, s, min_class_size, dataset, index_file, index_sha))
    return written


def summary(rows: list[Row], out_paths: Sequence[Path], min_class_size: int) -> str:
    by_cls = {c: len(v) for c, v in group_by_class(rows).items()}
    lines = [f"{len(rows)} images, {len(by_cls)} classes: " + ", ".join(f"{c}={n}" for c, n in by_cls.items()),
             f"classes eligible as 'unknown' (>= {min_class_size}): {eligible_unknown_classes(rows, min_class_size)}",
             f"{len(out_paths)} files written:"]
    lines += [f"  {p.name}" for p in out_paths]
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=Path(__file__).with_name("index_carinthia_s.csv"))
    ap.add_argument("--from-class-dirs", type=Path, help="build the index from ROOT/<cls>/<image>.* instead of --index")
    ap.add_argument("--write-index", type=Path, help="with --from-class-dirs: save the built index CSV here")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("splits"))
    ap.add_argument("--dataset", default="carinthia-s")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(A_SEEDS))
    ap.add_argument("--b-seeds", type=int, nargs="+", default=None, help="seeds for split B (default: first A seed)")
    ap.add_argument("--no-b", action="store_true", help="skip split B (e.g. when adding extra A seeds for a k-shot study)")
    ap.add_argument("--kshot-seeds", type=int, nargs="+", default=list(KSHOT_SEEDS),
                    help="k-shot sampling seeds written into kshot_A_seed{s}.json (default 0 1 2)")
    ap.add_argument("--min-class-size", type=int, default=MIN_CLASS_SIZE)
    ap.add_argument("--no-stratify", action="store_true", help="plain random 70/10/20 instead of per-class stratified")
    ap.add_argument("--exclude", type=Path, default=Path(__file__).with_name("annotation_anomalies.csv"),
                    help="CSV with an `image` column; those ids are dropped from every split (audit log of bad masks)")
    a = ap.parse_args(argv)

    if a.from_class_dirs:
        rows = index_from_class_dirs(a.from_class_dirs)
        if not rows:
            print(f"no images under {a.from_class_dirs}")
            return 2
        index_file = portable_path(a.write_index or a.from_class_dirs)
        if a.write_index:
            write_index(rows, a.write_index)
            index_sha = sha256_file(a.write_index)
        else:
            index_sha = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    else:
        if not a.index.is_file():
            print(f"{a.index} not found - download the data, then build the index (see module docstring)")
            return 2
        rows, index_file, index_sha = read_index(a.index), portable_path(a.index), sha256_file(a.index)
    excluded = read_exclusions(a.exclude)
    if excluded:
        before = len(rows)
        rows = [r for r in rows if r["image"] not in excluded]
        print(f"excluded {before - len(rows)} image(s) listed in {a.exclude}: {sorted(excluded)}")

    paths = build_all(rows, a.out, a.dataset, index_file, index_sha, seeds=a.seeds, stratify=not a.no_stratify,
                      min_class_size=a.min_class_size, b_seeds=([] if a.no_b else a.b_seeds), kshot_seeds=a.kshot_seeds)
    print(summary(rows, paths, a.min_class_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
