"""degrade/nist_reference.py — NIST mds2-3838 as a reference scale on the SNR axis of the noise test.

    python degrade/nist_reference.py      # CPU -> results/raw_csv/nist_snr_reference.csv

No model is run on NIST (its line patterns are a different segmentation task). For every simulated image
setN_cex_noise_<idx>_contrast_<pct>.tiff (27 noise indices x 21 contrasts, sets 1-6, dataset v1.2.2) this measures
SNR4 / SNR9 with the shared RoughBench implementation (roughbench.snr, the same code as the Carinthia degradation),
foreground = orient_foreground(mask, noise-free contrast-100 image) (NIST convention: the brighter class), plus
SNR5 = mu_F / noise index (NIST's parametric SNR, for reference only). Every value is computed here from the images
and masks; none is copied from NIST's metrics tables. Sets 1, 2, 3, 5, 6 reproduce NIST's metrics CSV to machine
precision (tests/test_snr_nist.py). Set 4 uses the mask file corrected in v1.2 of the dataset (SHA-256 checked by
`set4_mask_file`). The set 4 metrics table is unchanged in v1.2 (metrics_sets.zip has the same SHA-256 as v1.0.0) and
is only approximately reproduced with the v1.2 mask, so set 4 rows are flagged `approximate = 1` and the figure's
reference ticks use sets 1, 2, 3, 5, 6 only. Larger NIST noise index = noisier (DATASET.md); never
mapped onto lambda.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from semfm_paths import NIST_DETECTION_LIMITS as NIST  # noqa: E402

OUT_CSV = REPO / "results" / "raw_csv" / "nist_snr_reference.csv"
SETS = (1, 2, 3, 4, 5, 6)
EXACT_SETS = (1, 2, 3, 5, 6)             # reproduce NIST's metrics CSV; set 4 -> approximate (see module docstring)
SET4_MASK = "mask_set4_cex_noise_000_contrast_100.tiff"
SET4_MASK_SHA256 = "5ceddce543413e10ad5bffdb32bd9bfb22b0e766899dbcb2aaf927cc74516548"   # mask_sets.zip v1.2.2
PAT = re.compile(r"set(\d)_cex_noise_(\d+)_contrast_(\d+)\.tiff$")


def read_tiff(p: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(p) as im:
        return np.asarray(im).astype(np.float32)


def set4_mask_file(root: Path = NIST) -> Path:
    """The v1.2 set-4 mask `root`/mask_sets/masks/mask_set4_... (roughbench.snr.nist_mask_file covers sets 1, 2, 3,
    5, 6 only). Raises if the file does not have the v1.2 SHA-256, e.g. when the tree was extracted from v1.0.0."""
    import hashlib

    p = root / "mask_sets" / "masks" / SET4_MASK
    if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == SET4_MASK_SHA256:
        return p
    raise FileNotFoundError(f"{p} is missing or not the v1.2 mask (sha256 {SET4_MASK_SHA256[:12]}...): "
                            "download mds2-3838 v1.2.2 (data/download.sh nist)")


def measure(root: Path = NIST, out_csv: Path | None = OUT_CSV) -> list[dict]:
    from roughbench.snr import SNR_VERSION, nist_mask_file, nist_snr, orient_foreground

    rows = []
    for s in SETS:
        mask = read_tiff(set4_mask_file(root) if s == 4 else nist_mask_file(root, s)) > 0
        ref = read_tiff(root / "mask_sets" / "masks" / f"set{s}_cex_noise_000_contrast_100.tiff")
        fg = orient_foreground(mask, ref)
        for p in sorted((root / f"set{s}").glob("*.tiff")):
            m = PAT.search(p.name)
            if not m:
                continue
            noise, con = int(m.group(2)), int(m.group(3))
            r = nist_snr(read_tiff(p), fg, noise_param=float(noise))
            rows.append(dict(set=s, noise_index=noise, contrast=con, snr4=round(r["snr4"], 5), snr9=round(r["snr9"], 5),
                             snr5=round(r["snr5"], 5), approximate=int(s not in EXACT_SETS), snr_version=SNR_VERSION))
        print(f"set{s}: {sum(r['set'] == s for r in rows)} images", flush=True)
    if out_csv is not None:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"wrote {out_csv.relative_to(REPO)} ({len(rows)} rows)")
    return rows


def reference_ticks(path: Path = OUT_CSV, key: str = "snr4", contrast: int = 100,
                    indices=(7, 28, 123, 529, 915)) -> list[tuple[int, float, float, float]]:
    """[(noise index, min, median, max of `key` over the exact sets at `contrast`), ...] for the figure."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["approximate"]) == 0 and int(r["contrast"]) == contrast]
    out = []
    for i in indices:
        v = np.array([float(r[key]) for r in rows if int(r["noise_index"]) == i])
        if len(v):
            out.append((i, float(v.min()), float(np.median(v)), float(v.max())))
    return out


if __name__ == "__main__":
    measure()
