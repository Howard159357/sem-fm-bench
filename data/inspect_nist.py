"""data/inspect_nist.py — facts about the NIST "Detection Limits for SEM Image Segmentation" set (mds2-3838 v1.2.2).

    python data/inspect_nist.py            # prints a Markdown section (paste/append into data/DATASET.md)
    python data/inspect_nist.py --json out.json

Reads ../../datasets/nist-detection-limits/{set1..set6, mask_sets, metrics_sets} (download.sh nist). Reports: grid of
noise x contrast levels per set, image format, mask format/foreground fraction/polarity (set4: the mask file corrected in v1.2),
the direction of the noise axis (measured background std and NIST's own SNR columns), and the metrics CSV schemas.
Nothing is written into the dataset folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from semfm_paths import NIST_DETECTION_LIMITS as ROOT  # noqa: E402
from degrade.nist_reference import set4_mask_file  # noqa: E402

NAME_RE = re.compile(r"^(set\d)_cex_noise_(\d{3})_contrast_(\d{3})\.tiff$")
PROBE_NOISE = ("007", "016", "034", "071", "147", "306", "635", "915")


def img(p: Path) -> np.ndarray:
    return np.array(Image.open(p))


def survey_sets() -> dict:
    out = {}
    for s in sorted(ROOT.glob("set[1-6]")):
        files = sorted(s.glob("*.tiff"))
        noises, contrasts, bad = set(), set(), []
        for f in files:
            m = NAME_RE.match(f.name)
            if m:
                noises.add(int(m.group(2))); contrasts.add(int(m.group(3)))
            else:
                bad.append(f.name)
        a = img(files[0])
        out[s.name] = dict(n=len(files), noise_levels=sorted(noises), contrast_levels=sorted(contrasts), unparsed=bad,
                           shape=list(a.shape), dtype=str(a.dtype), mode=Image.open(files[0]).mode)
    return out


def survey_masks() -> dict:
    out = {}
    for s in range(1, 7):
        mp = ROOT / "mask_sets" / "masks" / f"mask_set{s}_cex_noise_000_contrast_100.tiff"
        if s == 4:   # v1.2 mask (SHA-256 checked); a tree extracted from v1.0 keeps the old file -> reported as such
            try:
                mp = set4_mask_file(ROOT)
            except FileNotFoundError:
                pass
        cp = ROOT / "mask_sets" / "masks" / f"set{s}_cex_noise_000_contrast_100.tiff"
        m, c = img(mp), img(cp)
        u = np.unique(m)
        binary = len(u) == 2 and set(u.tolist()) == {0, 255}
        rec = dict(mask_file=str(mp.relative_to(ROOT)).replace("\\", "/"), clean_file=cp.name, shape=list(m.shape), dtype=str(m.dtype), binary=binary,
                   n_unique=int(len(u)), identical_to_clean=bool(np.array_equal(m, c)),
                   clean_range=[int(c.min()), int(c.max())])
        if binary:
            fg = m > 127
            rec.update(fg_fraction=round(float(fg.mean()), 4), clean_fg_mean=round(float(c[fg].mean()), 1),
                       clean_bg_mean=round(float(c[~fg].mean()), 1), fg_polarity="bright" if c[fg].mean() > c[~fg].mean() else "dark")
        out[f"set{s}"] = rec
    return out


def noise_axis(set_name: str = "set1") -> list[dict]:
    """Measured background/foreground std at contrast 100 along the noise axis (+ NIST's SNR5/PSNR columns)."""
    mp = ROOT / "mask_sets" / "masks" / f"mask_{set_name}_cex_noise_000_contrast_100.tiff"
    m = img(mp) > 127
    q = {}
    qp = ROOT / "metrics_sets" / "Image_quality" / f"data_quality_results_{set_name}.csv"
    if qp.is_file():
        for r in csv.DictReader(open(qp, newline="", encoding="utf-8-sig")):
            q[(r["Noise_level"], r["Contrast_level"])] = r
    rows = []
    for n in PROBE_NOISE:
        a = img(ROOT / set_name / f"{set_name}_cex_noise_{n}_contrast_100.tiff").astype(float)
        r = q.get((n, "100"), {})
        rows.append(dict(noise=int(n), bg_mean=round(float(a[~m].mean()), 1), bg_std=round(float(a[~m].std()), 2),
                         fg_mean=round(float(a[m].mean()), 1), fg_std=round(float(a[m].std()), 2),
                         clipped=round(float(((a == 0) | (a == 255)).mean()), 3),
                         nist_SNR5=round(float(r["SNR5"]), 3) if r else None, nist_PSNR=round(float(r["PSNR"]), 2) if r else None))
    return rows


def metrics_schema() -> dict:
    out = {}
    for p in sorted((ROOT / "metrics_sets").rglob("*.csv")):
        rows = list(csv.reader(open(p, newline="", encoding="utf-8-sig")))
        out[str(p.relative_to(ROOT)).replace("\\", "/")] = dict(rows=len(rows) - 1, columns=rows[0])
    return out


def markdown(sets: dict, masks: dict, axis: list[dict], schema: dict) -> str:
    L = ["## NIST Detection Limits for SEM Image Segmentation (mds2-3838 v1.2.2)  (`$SEMI_AI_DATASETS/nist-detection-limits`)",
         "",
         "Source: Bajcsy, Sathe, Vladar (2025), doi 10.18434/mds2-3838, NIST public-domain / licensing statement. "
         "`data/download.sh nist` fetches intensity_sets.zip, mask_sets.zip, metrics_sets.zip and README.txt (sha256-checked; "
         "AImodel_sets.zip is not fetched). Images are ARTIMAGEN simulations (Cizmar, Vladar, Postek 2009).",
         "", "### Intensity sets", "",
         "| set | images | size / format | noise levels | contrast levels |", "|---|---|---|---|---|"]
    for k, v in sets.items():
        L.append(f"| {k} | {v['n']} | {v['shape'][0]}x{v['shape'][1]} {v['dtype']} ({v['mode']}) | {len(v['noise_levels'])} | {len(v['contrast_levels'])} |")
    v = next(iter(sets.values()))
    L += ["", f"All sets share one grid: noise in {{{', '.join(map(str, v['noise_levels']))}}} ({len(v['noise_levels'])} levels) x "
             f"contrast in {{{', '.join(map(str, v['contrast_levels']))}}} % ({len(v['contrast_levels'])} levels) = "
             f"{len(v['noise_levels']) * len(v['contrast_levels'])} images per set. File name `setN_cex_noise_NNN_contrast_CCC.tiff`.",
          "", "### Masks (`mask_sets/masks/`: one mask + one noise-free contrast-100 clean image per set)", "",
          "| set | binary mask | fg fraction | fg polarity (clean image) | clean fg / bg mean | note |", "|---|---|---|---|---|---|"]
    for k, r in masks.items():
        note = ("**mask file of v1.0 is not a binary mask (it matches the clean intensity image); download v1.2.2**"
                if r["identical_to_clean"] else "mask file corrected in v1.2" if k == "set4" else "")
        if r["binary"]:
            L.append(f"| {k} | yes | {r['fg_fraction']:.3f} | {r['fg_polarity']} | {r['clean_fg_mean']} / {r['clean_bg_mean']} | {note} |")
        else:
            L.append(f"| {k} | **no** ({r['n_unique']} grey levels) | - | - | - | {note} |")
    L += ["", "### Direction of the noise axis (set1, contrast 100, measured inside/outside the mask; NIST's own SNR5 / PSNR columns alongside)", "",
          "| noise | bg std | fg std | saturated pixels (0 or 255) | NIST SNR5 | NIST PSNR |", "|---|---|---|---|---|---|"]
    for r in axis:
        L.append(f"| {r['noise']} | {r['bg_std']} | {r['fg_std']} | {r['clipped']} | {r['nist_SNR5']} | {r['nist_PSNR']} |")
    L += ["", "**Conclusion: a larger NIST noise value means MORE noise** (007 is almost clean, 915 is almost all saturated pixels). "
             "It is a noise-strength parameter, **not** the expected electrons per pixel lambda used by RoughBench (where larger = cleaner). "
             "The benchmark's lambda grid {7, ..., 915} must therefore not be mapped onto this grid (opposite direction), and its intermediate values "
             "(15/30/60/120/250/500) are not on NIST's discrete grid (16/28/59/123/255/529).",
          "", "### metrics_sets contents", ""]
    for k, v in schema.items():
        L.append(f"- `{k}`: {v['rows']} rows; columns {', '.join(v['columns'][:8])}{' ...' if len(v['columns']) > 8 else ''}")
    L += ["", "`Image_quality/data_quality_results_setN.csv`: per-image SNR1-SNR10, fg/bg mean and variance, Michelson/RMS contrast, SSIM, "
             "PSNR, edge density, MI/NMI/CE. `CsvCollection-UNet-SEM-sim-eval{31,51,71}`: per-image Dice of NIST's three U-Nets on set6 "
             "(external reference for our Dice-vs-SNR curve).", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    sets, masks, axis, schema = survey_sets(), survey_masks(), noise_axis(), metrics_schema()
    if a.json:
        a.json.write_text(json.dumps(dict(sets=sets, masks=masks, noise_axis=axis, metrics=schema), indent=1), encoding="utf-8")
    print(markdown(sets, masks, axis, schema))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
