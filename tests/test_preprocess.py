"""Tests for the loading-time rules in data/preprocess.py (right-border crop, mask threshold, reflect padding)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import preprocess as pp  # noqa: E402

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "carinthia"


def fake_image(border: int, h=480, w=480, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(20, 235, size=(h, w), dtype=np.uint8)   # no accidental all-black column
    if border:
        img[:, w - border:] = 0
    return img


def test_crop_shape_and_content():
    img = fake_image(3)
    out = pp.crop_right_border(img)
    assert out.shape == pp.CROPPED_HW == (480, 476)
    assert np.array_equal(out, img[:, :476])
    assert pp.crop_right_border(np.zeros((480, 480, 3), np.uint8)).shape == (480, 476, 3)
    with pytest.raises(ValueError):
        pp.crop_right_border(np.zeros((480, 3), np.uint8))


@pytest.mark.parametrize("border", [0, 2, 3])
def test_no_black_column_remains_after_crop(border):
    img = fake_image(border)
    assert pp.black_right_columns(img) == border
    assert pp.black_right_columns(pp.crop_right_border(img)) == 0


def test_mask_threshold_is_128_and_channels_are_handled():
    m = np.array([[0, 1, 127, 128, 200, 255]], np.uint8)
    assert pp.binarize_mask(m).tolist() == [[False, False, False, True, True, True]]
    rgba = np.zeros((1, 2, 4), np.uint8); rgba[..., 3] = 255; rgba[0, 1, 1] = 200   # alpha must be ignored
    assert pp.binarize_mask(rgba).tolist() == [[False, True]]
    assert pp.binarize_mask(m, thr=1).tolist() == [[False, True, True, True, True, True]]


def test_mask_and_image_get_the_same_crop(tmp_path):
    from PIL import Image

    img = fake_image(3)
    mask = np.zeros((480, 480), np.uint8); mask[100:200, 100:200] = 255; mask[:, 477:] = 255
    mask[50, 50] = 100                                                 # anti-aliased pixel below 128 -> background
    Image.fromarray(img).save(tmp_path / "img.jpg"); Image.fromarray(mask).save(tmp_path / "mask.png")
    i, m = pp.load_image(tmp_path / "img.jpg"), pp.load_mask(tmp_path / "mask.png")
    assert i.shape == m.shape == (480, 476) and m.dtype == bool
    assert m[150, 150] and not m[50, 50] and not m[:, 470:].any()    # border part of the mask is gone
    assert pp.load_image(tmp_path / "img.jpg", crop=False).shape == (480, 480)


def test_pad_to_multiple_reflects_and_unpads():
    img = fake_image(0)[:, :476]
    padded, h, w = pp.pad_to_multiple(img, 16)
    assert padded.shape == (480, 480) and (h, w) == (480, 476)
    assert np.array_equal(padded[:, 476:], img[:, 474:470:-1])        # reflect: cols 475,474,473,472 mirrored
    assert pp.black_right_columns(padded) == 0                         # no dark border re-created
    assert np.array_equal(pp.unpad(padded, h, w), img)
    same, h2, w2 = pp.pad_to_multiple(np.zeros((480, 480)), 16)
    assert same.shape == (480, 480) and (h2, w2) == (480, 480)
    edge, _, _ = pp.pad_to_multiple(img, 16, mode="edge")
    assert (edge[:, 476:] == img[:, 475:476]).all()
    with pytest.raises(ValueError):
        pp.pad_to_multiple(img, 16, mode="constant")
    # torch tensors go through unpad unchanged in semantics
    import torch
    t = torch.zeros(2, 1, 480, 480)
    assert tuple(pp.unpad(t, 480, 476).shape) == (2, 1, 480, 476)


@pytest.mark.skipif(not (DATASET / "data" / "carinthia.csv").is_file(), reason="Carinthia not downloaded")
def test_real_carinthia_border_rule_holds_on_samples():
    """Classes 1-5: 3-px border, class 6: 2-px (per dataset html); crop removes it in every case."""
    with open(DATASET / "data" / "carinthia.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    by_cls: dict[str, list[dict]] = {}
    for r in rows:
        by_cls.setdefault(r["label"], []).append(r)
    for cls, items in sorted(by_cls.items()):
        for r in items[:5]:
            raw = pp.load_image(DATASET / r["image_path"], crop=False)
            assert raw.shape == (480, 480)
            assert pp.black_right_columns(raw) <= pp.RIGHT_CROP_PX, (cls, r["file_name"])
            assert pp.black_right_columns(pp.load_image(DATASET / r["image_path"])) == 0, (cls, r["file_name"])
