"""degrade/nist_grid.py (contrast, RoughBench Poisson noise, measured SNR) — synthetic images, CPU only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))

pytest.importorskip("roughbench")
from degrade import nist_grid as ng  # noqa: E402


def _img():
    rng = np.random.default_rng(0)
    img = np.full((96, 96), 60, np.uint8)
    gt = np.zeros((96, 96), bool)
    gt[30:60, 30:60] = True
    img[gt] = 200
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), gt


def test_grid_from_c_split():
    from carinthia import load_split

    g = ng.grid(load_split("C_seed0.json"))
    assert g[0] == ng.CLEAN_CELL and len(g) == 1 + 8 * 5
    assert (7.0, 100) in g and (915.0, 25) in g


def test_clean_cell_is_identity():
    img, gt = _img()
    out, info = ng.degrade(img, gt, "x", None, 100)
    assert np.array_equal(out, img) and info["lam"] == "inf"


def test_noise_is_deterministic_per_cell_and_differs_between_cells():
    img, gt = _img()
    a = ng.degrade(img, gt, "x", 15.0, 100)[0]
    b = ng.degrade(img, gt, "x", 15.0, 100)[0]
    c = ng.degrade(img, gt, "y", 15.0, 100)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_snr_falls_with_lambda_and_contrast():
    img, gt = _img()
    s = {lam: ng.degrade(img, gt, "x", lam, 100)[1]["snr9"] for lam in (7.0, 60.0, 915.0)}
    assert s[7.0] < s[60.0] < s[915.0]
    lo = ng.degrade(img, gt, "x", 915.0, 25)[1]["snr9"]
    assert lo < s[915.0]


def test_contrast_keeps_substrate_level():
    clean = np.array([0.2, 0.2, 1.0], np.float32)
    out = ng.apply_contrast(clean, 0.2, 25)
    assert out[0] == pytest.approx(0.2) and out[2] == pytest.approx(0.4)


def test_lambda_mean_and_reference():
    img, gt = _img()
    info = ng.degrade(img, gt, "x", 60.0, 100)[1]
    assert info["ref"] == pytest.approx(np.percentile(img, ng.REF_PERCENTILE))
    assert info["lambda_mean"] == pytest.approx(60.0 * (img / info["ref"]).mean(), rel=1e-3)


def test_clean_class_has_no_snr():
    img, _ = _img()
    info = ng.degrade(img, np.zeros_like(img, bool), "x", 60.0, 100)[1]
    assert np.isnan(info["snr4"]) and np.isnan(info["snr9"])


def test_foreground_is_the_brighter_class():
    img, gt = _img()
    assert ng.foreground(gt, img)[45, 45]            # defect brighter -> defect is foreground
    assert not ng.foreground(gt, 255 - img)[45, 45]  # defect darker -> background is foreground (NIST convention)


def test_min_credible_snr_interpolates_threshold():
    sys.path.insert(0, str(REPO / "results"))
    import plot_dice_snr as pds

    snr = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    dice = np.array([0.1, 0.5, 0.8, 0.9, 0.9])
    v = pds.min_credible_snr(snr, dice, clean_dice=1.0, fraction=0.85)     # crosses 0.85 between 4 and 8
    assert 4.0 < v < 8.0 and v == pytest.approx(np.exp(np.log(4) + 0.5 * np.log(2)))
    assert np.isnan(pds.min_credible_snr(snr, np.full(5, 0.99), 1.0))      # credible on the whole grid
    assert np.isinf(pds.min_credible_snr(snr, np.full(5, 0.1), 1.0))       # never credible
    assert np.allclose(pds.isotonic(np.arange(4.0), np.array([1.0, 3.0, 2.0, 4.0])), [1.0, 2.5, 2.5, 4.0])
