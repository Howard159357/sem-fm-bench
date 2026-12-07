"""Tests for data/carinthia.py (index + split loading, dataset tensors). Real-data parts skip when Carinthia-S is absent."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))
import carinthia as ca  # noqa: E402

HAVE_DATA = (ca.CARINTHIA_S / "data" / "carinthia-s.csv").is_file() and ca.INDEX.is_file() and (ca.SPLITS / "A_seed0.json").is_file()


def test_to_tensor_image_normalization():
    img = np.full((4, 6), 255, np.uint8)
    x = ca.to_tensor_image(img)
    assert x.shape == (3, 4, 6) and x.dtype == np.float32
    assert np.allclose(x[0], (1 - 0.485) / 0.229) and np.allclose(x[2], (1 - 0.406) / 0.225)
    assert np.allclose(ca.to_tensor_image(img, normalize=False), 1.0)


@pytest.mark.skipif(not HAVE_DATA, reason="Carinthia-S / index / splits not available")
def test_split_items_and_exclusion():
    index = ca.load_index()
    assert len(index) == 4591 and "8b782473c99742e394df74b430412232" in index          # index keeps every image
    parts = {p: ca.load_split_items("A_seed0.json", p, index) for p in ("train", "val", "test")}
    ids = [it.image_id for p in parts.values() for it in p]
    assert len(ids) == len(set(ids)) == 4590                                          # anomaly excluded from the splits
    assert "8b782473c99742e394df74b430412232" not in ids
    k4 = ca.kshot_items("kshot_A_seed0.json", 4, 0, index)
    train_ids = {it.image_id for it in parts["train"]}
    assert all(it.image_id in train_ids for it in k4) and len(k4) == 4 * 5 + 3          # class 5 has only 3 train imgs


@pytest.mark.skipif(not HAVE_DATA, reason="Carinthia-S / index / splits not available")
def test_dataset_tensors_and_valid_mask():
    import torch

    items = ca.load_split_items("A_seed0.json", "val")[:3]
    ds = ca.CarinthiaSeg(items, pad_multiple=32)
    s = ds[0]
    assert tuple(s["image"].shape) == (3, 480, 480) and tuple(s["mask"].shape) == (1, 480, 480)
    assert s["valid"].dtype == torch.bool and int(s["valid"][0, 0].sum()) == 476 and not s["valid"][0, :, 476:].any()
    assert not s["mask"][0, :, 476:].any()                                             # target is zero outside valid
    img = s["image"][0]                                                                # image padding is reflect
    assert torch.allclose(img[:, 476], img[:, 474]) and torch.allclose(img[:, 479], img[:, 471])
    ds_train = ca.CarinthiaSeg(items, pad_multiple=16, train=True, seed=1)
    t = ds_train[1]
    assert t["image"].shape[1] % 16 == 0 and t["image"].shape[2] % 16 == 0 and t["cls"] == items[1].cls


@pytest.mark.skipif(not HAVE_DATA, reason="Carinthia-S / index / splits not available")
def test_cache_is_bit_identical_to_uncached():
    import torch

    items = ca.load_split_items("A_seed0.json", "val")[:6]
    for train in (False, True):
        a = ca.CarinthiaSeg(items, pad_multiple=32, train=train, seed=3, cache=False)
        b = ca.CarinthiaSeg(items, pad_multiple=32, train=train, seed=3, cache=True)
        assert b.cache_bytes() == 6 * 476 * 480 * 2 and a.cache_bytes() == 0
        for i in range(len(items)):
            sa, sb = a[i], b[i]                                   # same rng consumption order -> same augmentation
            for k in ("image", "mask", "valid"):
                assert torch.equal(sa[k], sb[k]), (train, i, k)
            assert sa["cls"] == sb["cls"] and sa["id"] == sb["id"]


@pytest.mark.skipif(not HAVE_DATA, reason="Carinthia-S / index / splits not available")
def test_pad14_is_square_and_rotation_safe():
    import torch

    items = ca.load_split_items("A_seed0.json", "val")[:4]
    ds = ca.CarinthiaSeg(items, pad_multiple=14, train=True, seed=0)
    shapes = {tuple(ds[i]["image"].shape) for i in range(4)}
    assert shapes == {(3, 490, 490)}                                        # 476x480 crop, any rotation -> 490x490
    s = ca.CarinthiaSeg(items, pad_multiple=14)[0]
    assert int(s["valid"][0].sum()) == 476 * 480 and not s["mask"][0, 480:].any() and not s["mask"][0, :, 476:].any()
    img = s["image"][0]
    assert torch.allclose(img[480], img[478]) and torch.allclose(img[:, 476], img[:, 474])   # reflect on both sides
