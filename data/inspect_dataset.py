"""data/inspect_dataset.py — scan an extracted dataset folder and write the statistics section of data/DATASET.md.

Reports: file counts by extension, directory tree (depth <= 3), image resolutions / PIL modes / dtypes,
mask format and value range (files whose path contains mask/label/seg/annot/gt), per-parent-folder image
counts (candidate classes), and a peek into CSV/JSON/TXT metadata files found in the tree.

    python data/inspect_dataset.py ../../datasets/carinthia   --name "Carinthia v2" --out data/DATASET.md
    python data/inspect_dataset.py ../../datasets/carinthia-s --name "Carinthia-S"  --out data/DATASET.md --append
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_HINTS = ("mask", "label", "seg", "annot", "gt")
META_EXT = {".csv", ".json", ".txt", ".xlsx", ".html"}


def is_mask_path(p: Path) -> bool:
    s = str(p).lower()
    return any(h in s for h in MASK_HINTS)


def tree(root: Path, depth: int = 3) -> list[str]:
    lines = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) > depth or any(part.startswith("_archive") for part in rel.parts):
            continue
        if p.is_dir():
            n_files = sum(1 for q in p.iterdir() if q.is_file())
            n_dirs = sum(1 for q in p.iterdir() if q.is_dir())
            lines.append(f"{'  ' * (len(rel.parts) - 1)}{rel.name}/  ({n_files} files, {n_dirs} dirs)")
    return lines


def image_stats(files: list[Path], sample: int | None) -> dict:
    sizes: collections.Counter = collections.Counter()
    modes: collections.Counter = collections.Counter()
    uniques: collections.Counter = collections.Counter()
    ranges: list[tuple[int, int, str]] = []
    picked = files if sample is None else files[:: max(1, len(files) // sample)]
    for p in picked:
        try:
            with Image.open(p) as im:
                modes[im.mode] += 1
                sizes[f"{im.width}x{im.height}"] += 1
                arr = np.asarray(im)
        except Exception as e:  # noqa: BLE001 - report unreadable files instead of aborting the scan
            modes[f"ERROR {type(e).__name__}"] += 1
            continue
        ranges.append((int(arr.min()), int(arr.max()), str(arr.dtype)))
        if arr.size and arr.ndim <= 3:
            u = np.unique(arr)
            uniques[str(len(u)) if len(u) <= 8 else ">8"] += 1
    return {"n": len(files), "n_inspected": len(picked), "sizes": sizes, "modes": modes,
            "ranges": ranges, "uniques": uniques}


def class_counts_from_dirs(files: list[Path], root: Path) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for p in files:
        parts = p.relative_to(root).parts
        c[parts[-2] if len(parts) >= 2 else "(root)"] += 1
    return c


def peek_meta(p: Path, n: int = 5) -> str:
    try:
        if p.suffix.lower() == ".csv":
            with open(p, newline="", encoding="utf-8", errors="replace") as f:
                rows = [r for _, r in zip(range(n), csv.reader(f))]
            return "; ".join(",".join(r) for r in rows)
        if p.suffix.lower() == ".json":
            d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            keys = list(d)[:8] if isinstance(d, dict) else "-"
            return f"{type(d).__name__} with {len(d)} entries; keys: {keys}"
        if p.suffix.lower() == ".txt":
            return " | ".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:n])
    except Exception as e:  # noqa: BLE001
        return f"(unreadable: {e})"
    return f"{p.stat().st_size / 1e6:.1f} MB"


def fmt_counter(c: collections.Counter, top: int = 12) -> str:
    return ", ".join(f"{k}: {v}" for k, v in c.most_common(top)) or "-"


def report(root: Path, name: str, sample: int | None) -> str:
    files = [p for p in root.rglob("*") if p.is_file() and "_archive" not in p.parts and p.name != ".gitkeep"]
    by_ext = collections.Counter(p.suffix.lower() for p in files)
    imgs = [p for p in files if p.suffix.lower() in IMG_EXT and not is_mask_path(p)]
    masks = [p for p in files if p.suffix.lower() in IMG_EXT and is_mask_path(p)]
    metas = [p for p in files if p.suffix.lower() in META_EXT]
    out = [f"## {name}  (`$SEMI_AI_DATASETS/{root.resolve().name}`)\n",
           f"- files: {len(files)} - by extension: {fmt_counter(by_ext)}",
           f"- images (non-mask): {len(imgs)}; mask-like images: {len(masks)}; metadata files: {len(metas)}", "",
           "### Directory tree (depth <= 3)", "```", *tree(root), "```", ""]
    for title, group in (("Images", imgs), ("Masks", masks)):
        if not group:
            continue
        s = image_stats(group, sample)
        out += [f"### {title}: {s['n']} files ({s['n_inspected']} opened)",
                f"- resolutions: {fmt_counter(s['sizes'])}", f"- PIL modes: {fmt_counter(s['modes'])}"]
        if s["ranges"]:
            mins = min(r[0] for r in s["ranges"])
            maxs = max(r[1] for r in s["ranges"])
            dtypes = collections.Counter(r[2] for r in s["ranges"])
            out.append(f"- pixel value range over inspected files: [{mins}, {maxs}]; dtypes: {fmt_counter(dtypes)}")
            if title == "Masks":
                out.append(f"- distinct values per mask (count, '>8' if more): {fmt_counter(s['uniques'])}")
        out.append(f"- per parent-folder counts (candidate classes): {fmt_counter(class_counts_from_dirs(group, root), 20)}")
        out.append("")
    if metas:
        out.append("### Metadata files")
        out += [f"- `{p.relative_to(root).as_posix()}` - {peek_meta(p)}" for p in metas[:30]]
        out.append("")
    out.append("### TODO (fill by hand after reading the dataset html): class names, class->count table, "
               "image<->mask pairing rule, mask semantics (foreground value), known duplicates/quirks.\n")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("DATASET.md"))
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--sample", type=int, default=None, help="open only ~N evenly spaced files per group (default: all)")
    a = ap.parse_args(argv)
    has_files = a.root.is_dir() and any(p.is_file() and p.name != ".gitkeep" for p in a.root.rglob("*"))
    if not has_files:
        print(f"{a.root} is empty or missing - run data/download.sh first")
        return 2
    text = report(a.root, a.name, a.sample)
    mode = "a" if a.append and a.out.exists() else "w"
    with open(a.out, mode, encoding="utf-8") as f:
        if mode == "w":
            f.write("# DATASET.md - SEM-FM-Bench data statistics\n\n")
        f.write(text + "\n")
    print(f"wrote {a.out} ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
