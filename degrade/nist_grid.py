"""Split C — noise degradation of the Carinthia-S test images. Test set only, no training.

Grid (read from data/splits/C_seed{s}.json, never hard-coded here):
    Poisson lambda in {7, 15, 30, 60, 120, 250, 500, 915} x contrast in {100, 75, 50, 35, 25} %.

Lambda: `lam` = expected electrons per pixel at the reference
intensity 1.0, RoughBench `add_noise(clean, lam, reference="unit")`; larger = cleaner. NOT the NIST noise index
(larger = noisier); the two axes are aligned only through measured SNR. CSV column `lambda_mean` = lam * clean.mean()
(RoughBench's name).

Steps for one test image (uint8, right-cropped) and one grid cell (lam, contrast c):
  1. unit scale     clean = img / ref, ref = the image's REF_PERCENTILE-th grey level (default 99.5)  [default]
  2. contrast       clean = i_sub + c * (clean - i_sub), i_sub = median of the GT background            [split C]
                    (class 6: empty GT -> median of the whole image)
  3. noise          noisy = roughbench add_noise(clean, lam, reference="unit", rng=seed(image, lam, c))  (RoughBench, unchanged)
  4. back to grey   noisy * ref, rounded and clipped to uint8 -> fed to the model like any test image
  5. SNR            snr4 / snr9 of the NOISY image (roughbench.snr, population moments) with
                    fg = orient_foreground(GT, original image): the brighter class, NIST convention   [default]
                    class 6 has no foreground -> NaN (reported through fpr_clean instead)
The original images already carry SEM noise, so curves use the MEASURED SNR on the x axis, never the nominal lam.
Noise is seeded per (image, lam, contrast) so every model sees exactly the same degraded pixels.
"""
from __future__ import annotations

import hashlib

import numpy as np

REF_PERCENTILE = 99.5
CLEAN_CELL = (None, 100)                # (lam, contrast %) of the un-degraded reference cell


def grid(c_split: dict) -> list[tuple[float | None, int]]:
    """[(lam, contrast %), ...] from a C_seed json: the clean reference cell first, then lam x contrast."""
    g = c_split["grid"]
    return [CLEAN_CELL] + [(float(l), int(c)) for l in g["poisson_lambda"] for c in g["contrast_percent"]]


def cell_seed(image_id: str, lam: float | None, contrast: int) -> int:
    h = hashlib.sha256(f"{image_id}|{lam}|{contrast}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def reference_level(img_u8: np.ndarray, q: float = REF_PERCENTILE) -> float:
    return max(float(np.percentile(img_u8, q)), 1.0)


def substrate_level(clean: np.ndarray, gt: np.ndarray) -> float:
    bg = clean[~gt] if gt.any() and (~gt).any() else clean.ravel()
    return float(np.median(bg))


def apply_contrast(clean: np.ndarray, i_sub: float, contrast_percent: int) -> np.ndarray:
    c = contrast_percent / 100.0
    return (i_sub + c * (clean - i_sub)).astype(np.float32)


def foreground(gt: np.ndarray, img_u8: np.ndarray) -> np.ndarray | None:
    """NIST convention: the brighter class of the original image; None when the GT is empty or full."""
    if not gt.any() or gt.all():
        return None
    from roughbench.snr import orient_foreground

    return orient_foreground(gt, img_u8.astype(np.float32))


def degrade(img_u8: np.ndarray, gt: np.ndarray, image_id: str, lam: float | None, contrast: int) -> tuple[np.ndarray, dict]:
    """-> (degraded uint8 image, info dict: lam, contrast, lambda_mean, snr4, snr9, ref, i_sub)."""
    ref = reference_level(img_u8)
    clean = img_u8.astype(np.float32) / ref
    i_sub = substrate_level(clean, gt)
    clean = np.clip(apply_contrast(clean, i_sub, contrast), 0.0, None)
    if lam is None:
        noisy = clean
    else:
        from roughbench.gen.noise import add_noise

        noisy = add_noise(clean, lam, rng=cell_seed(image_id, lam, contrast), reference="unit")
    out = np.clip(np.rint(noisy * ref), 0, 255).astype(np.uint8)
    info = dict(lam="inf" if lam is None else lam, contrast=contrast,
                lambda_mean=float("nan") if lam is None else float(lam * clean.mean()), ref=ref, i_sub=i_sub * ref)
    fg = foreground(gt, img_u8)
    if fg is None:
        info.update(snr4=float("nan"), snr9=float("nan"))
    else:
        from roughbench.snr import snr

        x = out.astype(np.float32)
        info.update(snr4=float(snr(x, fg, "snr4")), snr9=float(snr(x, fg, "snr9")))
    return out, info


def snr_version() -> str:
    from roughbench.snr import SNR_VERSION

    return SNR_VERSION
