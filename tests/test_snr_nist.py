"""SNR definition shared with RoughBench (roughbench.snr-1.0): regression against NIST mds2-3838 metrics CSV.

SNR4 = mean_F / std_B (inverse CV, main axis), SNR9 = (mean_F - mean_B) / std_B (CNR, secondary); population moments;
NIST's "Foreground" is the BRIGHTER class of the noise-free reference image (mask > 0 in set1/set5, mask == 0 in
set2/3/6) -> roughbench.snr.orient_foreground. Skips when roughbench or the NIST data is absent.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from semfm_paths import NIST_DETECTION_LIMITS as ROOT  # noqa: E402

rb = pytest.importorskip("roughbench.snr")
HAVE_NIST = (ROOT / "set1").is_dir() and (ROOT / "mask_sets" / "masks").is_dir() and (ROOT / "metrics_sets" / "Image_quality").is_dir()

# (set, noise, contrast) probes incl. a dark-foreground set where the mask polarity is inverted
PROBES = [("set1", "007", "100"), ("set1", "071", "100"), ("set1", "915", "100"), ("set1", "007", "016"), ("set1", "147", "048"),
          ("set2", "016", "048"), ("set3", "034", "100"), ("set5", "123", "027"), ("set6", "007", "100")]


def _img(p: Path) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(p))


def test_version_and_aliases():
    assert rb.SNR_VERSION.startswith("roughbench.snr-1.")   # 1.0 -> 1.1 added linescan_snr only; SNR1-10 unchanged
    assert rb.SNR_ALIASES["invcv"] == "snr4" and rb.SNR_ALIASES["cnr"] == "snr9" and rb.SNR_ALIASES["invcv_param"] == "snr5"


def test_scale_invariance_and_polarity_synthetic():
    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), bool); mask[16:48, 16:48] = True
    img = np.where(mask, 200.0, 80.0) + rng.normal(0, 10, (64, 64))
    a = rb.snr(img, mask, "snr4"); b = rb.snr(img / 255.0, mask, "snr4")
    assert a == pytest.approx(b, rel=1e-9) and a == pytest.approx(200 / 10, rel=0.15)
    assert rb.snr(img, mask, "snr9") == pytest.approx(120 / 10, rel=0.15)
    assert rb.snr(img, mask, "invcv") == a and rb.snr(img, mask, "cnr") == rb.snr(img, mask, "snr9")
    assert np.array_equal(rb.orient_foreground(~mask, img), mask)      # brighter class wins regardless of label


@pytest.mark.skipif(not HAVE_NIST, reason="NIST detection-limits data not available")
@pytest.mark.parametrize("s,n,c", PROBES)
def test_matches_nist_csv(s, n, c):
    rows = {(r["Noise_level"], r["Contrast_level"]): r
            for r in csv.DictReader(open(ROOT / "metrics_sets" / "Image_quality" / f"data_quality_results_{s}.csv", newline="", encoding="utf-8-sig"))}
    ref = _img(ROOT / "mask_sets" / "masks" / f"{s}_cex_noise_000_contrast_100.tiff")
    fg = rb.orient_foreground(_img(ROOT / "mask_sets" / "masks" / f"mask_{s}_cex_noise_000_contrast_100.tiff"), ref)
    img = _img(ROOT / s / f"{s}_cex_noise_{n}_contrast_{c}.tiff").astype(np.float64)
    r = rows[(n, c)]
    assert rb.snr(img, fg, "snr4") == pytest.approx(float(r["SNR4"]), rel=1e-6)
    assert rb.snr(img, fg, "snr9") == pytest.approx(float(r["SNR9"]), rel=1e-6)
    assert rb.snr(img, fg, "snr5", noise_param=int(n)) == pytest.approx(float(r["SNR5"]), rel=1e-6)
    d = rb.nist_snr(img, fg, noise_param=int(n))
    assert d["snr1"] == pytest.approx(float(r["SNR1"]), rel=1e-6)   # roughbench keys are lowercase


def test_reference_csv_has_six_sets_and_set4_is_approximate():
    """nist_snr_reference.csv (dataset v1.2.2): 6 sets x 567 images; only set 4 (corrected mask, NIST table not
    reproduced) is flagged approximate, so the figure ticks use sets 1, 2, 3, 5, 6."""
    from collections import Counter

    rows = list(csv.DictReader(open(REPO / "results" / "raw_csv" / "nist_snr_reference.csv", newline="", encoding="utf-8")))
    assert Counter(r["set"] for r in rows) == {str(s): 567 for s in range(1, 7)}
    assert {r["set"] for r in rows if r["approximate"] == "1"} == {"4"}


def test_set4_mask_file_checks_sha(tmp_path):
    from degrade.nist_reference import set4_mask_file

    (tmp_path / "mask_sets" / "masks").mkdir(parents=True)
    (tmp_path / "mask_sets" / "masks" / "mask_set4_cex_noise_000_contrast_100.tiff").write_bytes(b"v1.0 file")
    with pytest.raises(FileNotFoundError):
        set4_mask_file(tmp_path)
    if HAVE_NIST:
        m = _img(set4_mask_file(ROOT))
        assert set(np.unique(m).tolist()) == {0, 255}
