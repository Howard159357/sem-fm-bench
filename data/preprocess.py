"""data/preprocess.py — the ONE loading-time preprocessing every Carinthia / Carinthia-S experiment goes through.

Rules (see data/DATASET.md):
1. Right-border crop. Carinthia images carry a dark border on the RIGHT edge whose width depends on the class
   (3 px for classes 1-5, 2 px for class 6) - a trivial shortcut. Every image AND its mask is cropped by
   `RIGHT_CROP_PX` = 4 columns at load time: 480x480 -> 476 wide x 480 high. MIIC is NOT cropped.
2. Mask threshold. Masks are 0/255 PNGs with anti-aliased edges; a pixel is foreground when value >= `MASK_THR`
   (128): "covered more than half", consistent with SAM2-CD's geometric coverage ground truth. (`> 0` would dilate
   every foreground by one anti-aliased ring and hurt BF1@2px.)
3. Padding back to a multiple of the backbone patch size (476 -> 480) uses REFLECT padding on the right
   (`pad_to_multiple`), never zeros (zeros would re-create a dark border). Predictions are cropped back with
   `unpad` before any metric, and losses must ignore the padded columns (`pad_to_multiple` returns the valid width).

All backbones, adaptation methods and splits must call `load_image()` / `load_mask()` / `pad_to_multiple()` so the
rules are applied once, identically.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RIGHT_CROP_PX = 4
MASK_THR = 128
NATIVE_HW = (480, 480)
CROPPED_HW = (480, 480 - RIGHT_CROP_PX)   # (H, W) after the crop
DARK_THR = 16   # the border is JPEG-dark (mean ~5), not exactly 0; image content is ~90-110


def crop_right_border(arr: np.ndarray, px: int = RIGHT_CROP_PX) -> np.ndarray:
    """Drop the last `px` columns of a (H, W) or (H, W, C) array. Works for images and masks alike."""
    if px <= 0:
        return arr
    if arr.ndim < 2:
        raise ValueError(f"expected an image array, got shape {arr.shape}")
    if arr.shape[1] <= px:
        raise ValueError(f"image width {arr.shape[1]} <= crop {px}")
    return arr[:, : arr.shape[1] - px]


def black_right_columns(img: np.ndarray, thr: int = DARK_THR) -> int:
    """Number of trailing columns whose every pixel is <= thr (the border width). 0 means no border.

    Measured 2026-11-01 on all 4,591 Carinthia images: classes 1-5 -> 3 columns, class 6 -> 2 columns (one
    class-1 image has 2). No column is exactly 0 because of JPEG compression, hence the threshold.
    """
    g = img if img.ndim == 2 else img.max(axis=-1)
    n = 0
    for c in range(g.shape[1] - 1, -1, -1):
        if (g[:, c] <= thr).all():
            n += 1
        else:
            break
    return n


def binarize_mask(arr: np.ndarray, thr: int = MASK_THR) -> np.ndarray:
    """uint8 mask array (H, W) or (H, W, C) -> bool: max over RGB channels (alpha ignored) >= thr."""
    if arr.ndim == 3:
        arr = arr[..., :3].max(axis=-1)
    return arr >= thr


def pad_to_multiple(arr: np.ndarray, multiple: int = 16, mode: str = "reflect") -> tuple[np.ndarray, int, int]:
    """Pad H and W (bottom / right) up to the next multiple with reflect (default) or edge padding.

    Returns (padded, valid_h, valid_w) so callers can crop predictions back and mask the loss. Never pads with zeros.
    """
    if mode not in ("reflect", "edge"):
        raise ValueError("pad mode must be 'reflect' or 'edge' (zero padding would re-create a dark border)")
    h, w = arr.shape[:2]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return arr, h, w
    pad = [(0, ph), (0, pw)] + [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, pad, mode=mode), h, w


def unpad(arr: np.ndarray, valid_h: int, valid_w: int) -> np.ndarray:
    """Crop a padded (…, H, W) array back to the valid region (works for numpy arrays and torch tensors)."""
    return arr[..., :valid_h, :valid_w]


def load_image(path: str | Path, crop: bool = True) -> np.ndarray:
    """Grayscale uint8 (H, W) image, right border cropped by default."""
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))
    return crop_right_border(arr) if crop else arr


def load_mask(path: str | Path, crop: bool = True, thr: int = MASK_THR) -> np.ndarray:
    """Boolean (H, W) mask (value >= thr = foreground), cropped with the same rule as the image."""
    from PIL import Image

    with Image.open(path) as im:
        m = binarize_mask(np.asarray(im), thr)
    return crop_right_border(m) if crop else m
