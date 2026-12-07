"""Open-world clustering helpers (openworld.py) and MIIC kNN scoring (anomaly_miic.py). CPU only, no data
needed except the Carinthia-S index for the benchmark-image count."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))

import anomaly_miic as am  # noqa: E402
import openworld as ow  # noqa: E402
from backbones.frozen import mean_embedding, prepare  # noqa: E402


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.2
    s = rng.normal(size=500) + y * 1.0
    assert am.auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert am.auroc(np.arange(10), np.arange(10) >= 5) == 1.0
    assert np.isnan(am.auroc(np.arange(5), np.zeros(5)))


def test_nn_distance_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    t = torch.randn(300, 16, generator=g).half()
    b = torch.randn(1000, 16, generator=g).half()
    d = am.nn_distance(t, b, chunk_t=64, chunk_b=128)
    ref = torch.cdist(t.float(), b.float()).amin(1)
    assert torch.allclose(d, ref, atol=1e-3)


def test_maps_to_scores_shapes_and_crop():
    m = torch.zeros(2, 1, 37, 37)
    m[1, 0, 10, 10] = 5.0                       # one hot patch -> image 1 scores higher
    img, pix = am.maps_to_scores(m, 14, pix_res=64)
    assert img.shape == (2,) and pix.shape == (2, 64, 64)
    assert img[1] > img[0]


def test_gaussian_blur_preserves_mass_of_constant():
    x = torch.full((1, 1, 40, 40), 3.0)
    assert torch.allclose(am.gaussian_blur(x), x, atol=1e-5)


def test_prepare_crop_and_pad():
    a = np.full((476, 480), 128, np.uint8)
    x = prepare(a, 16, crop_rows=3)               # 470 rows -> padded to 480, 480 cols unchanged
    assert x.shape == (3, 480, 480)
    x14 = prepare(a, 14, crop_rows=0)              # 476 rows -> 476 (34 x 14), 480 cols -> 490
    assert x14.shape == (3, 476, 490)


def test_mean_embedding_unit_norm():
    e = mean_embedding(torch.randn(4, 8, 3, 3))
    assert torch.allclose(e.norm(dim=1), torch.ones(4))


def test_cluster_scores_separable_clusters():
    rng = np.random.default_rng(0)
    centres = np.eye(3) * 10
    x = np.concatenate([c + rng.normal(size=(40, 3)) for c in centres])
    y = np.repeat(np.array(["a", "b", "u"]), 40)
    r = ow.cluster_scores(x, y, seed=0, unknown="u")
    assert r["nmi"] == pytest.approx(1.0) and r["ari"] == pytest.approx(1.0)
    assert r["k_est"] == 3 and r["k_err"] == 0
    assert r["unknown_recall"] == pytest.approx(1.0)


def test_benchmark_items_exclude_annotation_anomaly():
    items = ow.benchmark_items()
    ids = {it.image_id for it in items}
    assert len(items) == 4590
    assert "8b782473c99742e394df74b430412232" not in ids
    assert sum(it.cls == "6" for it in items) == 226
