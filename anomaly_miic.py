"""anomaly_miic.py — anomaly detection on MIIC with frozen features + patch kNN (image / pixel AUROC,
compared with Barusco et al. 2025: CFA 99.0, PatchCore 93.3, PaDiM 84.9).

    python anomaly_miic.py dedup                          # CPU: train/test near-duplicate audit -> results/raw_csv/miic_duplicates.csv
    python anomaly_miic.py run --device cuda              # GPU: every backbone x protocol x seed -> results/raw_csv/anomaly_miic.csv
    python anomaly_miic.py run --device cpu --smoke       # smoke test (tiny bank / test set, no CSV)

Data (MIIC, Huang et al., ICIP 2021; non-commercial research only): $DATASETS/miic/Anomaly_train (25,276 jpg, 512x512 grey;
file names say where each image comes from: 23,888 train_normal_*, 1,272 test_normal_*, 116 test_abnormal_*) and
Anomaly_test/{normal_img, abnormal_img, abnormal_mask}. MIIC images are not cropped.

Protocols (clean = main, original = secondary, reported side by side):
  clean         memory bank sampled from the train_normal_* images only, minus exact pixel duplicates of any test image
                (the dedup audit finds none) -> no test image, normal or abnormal, can sit in the bank.
  clean_strict  sensitivity variant: additionally drops every train image whose 64 x 64 thumbnail correlates > 0.9 with
                some test image (look-alike tiles of the repetitive circuit layouts, not copies: full-resolution
                correlation of the closest pairs <= 0.987, mean abs. difference >= 2.9 grey levels).
  original      memory bank sampled from the Anomaly_train folder as distributed (contains the 1,272 test normals and the
                116 test anomalies).
Method: PatchCore-style nearest-neighbour scoring on the frozen
patch tokens of the last block (backbones/frozen.py, the same features as the linear-head arms); bank = BANK_IMAGES
random images per (protocol, seed); patch score = Euclidean distance to the nearest bank patch (k = 1); map upsampled
(bilinear) to 512 and smoothed with a Gaussian (sigma 4, as PatchCore); image score = max of the map. Pixel AUROC is
computed at PIX_RES x PIX_RES (map average-pooled, mask = area fraction >= 0.5) over all 1,388 test images.
SAM2 (`--backbones sam2_hiera_l`, not in the default list): frozen SAM2.1 Hiera-L image embedding
(backbones/frozen.SAM2NeckFeatures: 256-d FPN-neck output at stride 16 = what the mask decoder sees); the 512 image is
resized to SAM2's native 1024 frame -> 64 x 64 tokens (one per 8 x 8 input pixels, p = 8); everything else as above.
Token-density control (`--tokens 64`): the ViT-B backbones get inputs resized to 64 x patch (1024
for patch 16, 896 for DINOv2's patch 14) so their grid matches SAM2's 64 x 64; adapt = knn_frozen_tok64. Same bank,
k, smoothing and fp32 nn_distance; the 768-d bank (12.6 GB fp16) stays on the CPU and is sent in groups
(nn_distance_grouped, bit-identical to one nn_distance call). The main table stays at native resolution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from semfm_paths import MIIC, WEIGHTS  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))

TRAIN_DIR = MIIC / "Anomaly_train"
TEST_DIR = MIIC / "Anomaly_test"
OUT_CSV = REPO / "results" / "raw_csv" / "anomaly_miic.csv"
DUP_CSV = REPO / "results" / "raw_csv" / "miic_duplicates.csv"
BANK_IMAGES = 2000
SEEDS = (0, 1, 2)
PROTOCOLS = ("clean", "clean_strict", "original")
SIGMA = 4.0
PIX_RES = 256
CORR_SIDE = 64                         # look-alike audit: thumbnail side
CORR_THR = 0.9                         # look-alike audit: Pearson correlation above which a train image is excluded (clean_strict)
COLS = ["run_id", "seed", "backbone", "adapt", "shot", "protocol", "n_bank_images", "n_test_normal", "n_test_abnormal",
        "image_auroc", "pixel_auroc", "gpu_s", "timestamp"]


# --------------------------------------------------------------------------- data
def load_grey(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def test_set() -> tuple[list[Path], np.ndarray, list[Path | None]]:
    """(image paths, label 0 normal / 1 abnormal, mask path or None), normals first, sorted by name."""
    nrm = sorted((TEST_DIR / "normal_img").glob("*.jpg"))
    abn = sorted((TEST_DIR / "abnormal_img").glob("*.jpg"))
    masks = [TEST_DIR / "abnormal_mask" / f"{p.stem}_mask.jpg" for p in abn]
    missing = [m for m in masks if not m.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} abnormal masks missing, e.g. {missing[0]}")
    return nrm + abn, np.array([0] * len(nrm) + [1] * len(abn)), [None] * len(nrm) + masks


def load_mask(path: Path | None, shape=(512, 512)) -> np.ndarray:
    return np.zeros(shape, bool) if path is None else load_grey(path) > 127


def bank_pool(protocol: str) -> list[Path]:
    files = sorted(TRAIN_DIR.glob("*.jpg"))
    if protocol == "original":
        return files
    kinds = {"clean": ("exact_pixels",), "clean_strict": ("exact_pixels", "corr64")}[protocol]
    dup = flagged_duplicates(kinds)
    return [p for p in files if p.name.startswith("train_normal") and p.name not in dup]


# --------------------------------------------------------------------------- duplicate audit (CPU)
def _small(a: np.ndarray) -> np.ndarray:
    """64 x 64 bilinear thumbnail, zero mean, unit norm (dot product = Pearson correlation)."""
    from PIL import Image

    s = np.asarray(Image.fromarray(a).resize((CORR_SIDE, CORR_SIDE), Image.BILINEAR), np.float32).ravel()
    s = s - s.mean()
    return s / (np.linalg.norm(s) + 1e-6)


def dedup(out_csv: Path = DUP_CSV) -> list[dict]:
    """train_normal_* vs every test image: exact duplicates (md5 of decoded pixels) and look-alikes (Pearson correlation
    of 64 x 64 thumbnails > CORR_THR). A perceptual hash (dHash) was tried first and rejected: it flagged 4,954 train
    images whose full-resolution correlation with the matched test image has median 0.00 (repetitive circuit layouts)."""
    t0 = time.perf_counter()
    tests, _, _ = test_set()
    train = [p for p in sorted(TRAIN_DIR.glob("*.jpg")) if p.name.startswith("train_normal")]
    t_md5, t_small = {}, []
    for p in tests:
        a = load_grey(p)
        t_md5.setdefault(hashlib.md5(a.tobytes()).hexdigest(), p.name)
        t_small.append(_small(a))
    T = np.stack(t_small)
    rows = []
    for i in range(0, len(train), 2000):
        chunk = train[i:i + 2000]
        arrs = [load_grey(p) for p in chunk]
        C = np.stack([_small(a) for a in arrs]) @ T.T
        for p, a, c in zip(chunk, arrs, C):
            m = hashlib.md5(a.tobytes()).hexdigest()
            j = int(np.argmax(c))
            if m in t_md5:
                rows.append(dict(train_image=p.name, test_image=t_md5[m], kind="exact_pixels", corr64=1.0))
            elif c[j] > CORR_THR:
                rows.append(dict(train_image=p.name, test_image=tests[j].name, kind="corr64", corr64=round(float(c[j]), 4)))
        print(f"  {min(i + 2000, len(train))}/{len(train)} train images, {len(rows)} flagged, {time.perf_counter() - t0:.0f} s", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["train_image", "test_image", "kind", "corr64"]); w.writeheader(); w.writerows(rows)
    print(f"dedup: {len(train)} train_normal vs {len(tests)} test images -> {sum(r['kind'] == 'exact_pixels' for r in rows)} exact, "
          f"{sum(r['kind'] == 'corr64' for r in rows)} look-alikes (corr64 > {CORR_THR}) -> {out_csv.relative_to(REPO)} "
          f"({time.perf_counter() - t0:.0f} s)")
    return rows


def flagged_duplicates(kinds=("exact_pixels",)) -> set[str]:
    if not DUP_CSV.is_file():
        raise FileNotFoundError(f"{DUP_CSV} missing - run `python anomaly_miic.py dedup` first (clean protocols need it)")
    with open(DUP_CSV, newline="", encoding="utf-8") as f:
        return {r["train_image"] for r in csv.DictReader(f) if r["kind"] in kinds}


# --------------------------------------------------------------------------- features and scoring
def patch_features(model, p: int, paths: list[Path], device: str, batch: int = 16):
    """-> (N, C, h, w) float16 tensor on `device` (inputs reflect-padded from 512 to a multiple of p)."""
    import torch

    from backbones.frozen import feature_map, prepare

    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([prepare(load_grey(q), p) for q in paths[i:i + batch]]).to(device)
        out.append(feature_map(model, x).half())
    return torch.cat(out)


def nn_distance(test, bank, chunk_t: int = 4096, chunk_b: int = 65536):
    """test (T, C), bank (B, C) half tensors -> (T,) float32 Euclidean distance to the nearest bank row (fp32 math)."""
    import torch

    best = torch.full((test.shape[0],), float("inf"), device=test.device)
    bn = [(bank[j:j + chunk_b].float(), None) for j in range(0, bank.shape[0], chunk_b)]
    bn = [(b, (b * b).sum(1)) for b, _ in bn]
    for i in range(0, test.shape[0], chunk_t):
        t = test[i:i + chunk_t].float()
        tn = (t * t).sum(1, keepdim=True)
        m = best[i:i + chunk_t]
        for b, b2 in bn:
            d2 = (tn + b2[None] - 2 * t @ b.T).clamp_min_(0).amin(1)
            m = torch.minimum(m, d2)
        best[i:i + chunk_t] = m
    return best.sqrt()


def gaussian_blur(maps, sigma: float = SIGMA):
    import torch
    import torch.nn.functional as F

    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=maps.device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k /= k.sum()
    y = F.conv2d(F.pad(maps, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact ROC AUC via the rank-sum (Mann-Whitney U); continuous scores (ties are negligible)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def patch_rows(model, p: int, paths: list[Path], device: str, out_device, batch: int = 8):
    """Like patch_features, but returns the tokens already flattened: ((N*h*w, C) float16 on `out_device`, (h, w)),
    rows in (image, row, col) order = the order score_maps uses. Preallocated, so no second copy is ever made
    (token-density control: 1,388 x 64 x 64 x 768 fp16 = 8.7 GB, a 2,000-image bank = 12.6 GB)."""
    import torch

    from backbones.frozen import feature_map, prepare

    out, hw = None, None
    for i in range(0, len(paths), batch):
        x = torch.stack([prepare(load_grey(q), p) for q in paths[i:i + batch]]).to(device)
        f = feature_map(model, x).half()
        b, c, h, w = f.shape
        if out is None:
            out, hw = torch.empty((len(paths) * h * w, c), dtype=torch.float16, device=out_device), (h, w)
        out[i * h * w:(i + b) * h * w] = f.permute(0, 2, 3, 1).reshape(-1, c).to(out_device)
    return out, hw


def nn_distance_grouped(test, bank, group: int = 8 * 65536, chunk_b: int = 65536):
    """nn_distance against a bank that does not fit on the GPU in fp32: the bank (any device, e.g. CPU) is sent in
    groups of `group` rows (a multiple of chunk_b, so the chunks are exactly those nn_distance would use) and the
    per-group nearest distances are min-combined. Bit-identical to nn_distance(test, bank) (sqrt is monotone)."""
    import torch

    if group % chunk_b:
        raise ValueError("group must be a multiple of chunk_b")
    best = None
    for j in range(0, bank.shape[0], group):
        d = nn_distance(test, bank[j:j + group].to(test.device), chunk_b=chunk_b)
        best = d if best is None else torch.minimum(best, d)
    return best


def score_maps(test_f, bank_f):
    """(N, C, h, w) test and (M, C, h', w') bank features -> (N, 1, h, w) nearest-neighbour patch distances."""
    n, c, h, w = test_f.shape
    d = nn_distance(test_f.permute(0, 2, 3, 1).reshape(-1, c), bank_f.permute(0, 2, 3, 1).reshape(-1, c))
    return d.view(n, 1, h, w)


def maps_to_scores(m, p: int, pix_res: int = PIX_RES):
    """Patch-distance maps (N, 1, h, w) over the padded input (patch p) -> (image scores (N,), pixel maps (N, R, R)):
    upsample to the padded size, crop back to 512 x 512, Gaussian smoothing, max = image score."""
    import torch.nn.functional as F

    n, _, h, w = m.shape
    full = F.interpolate(m, size=(h * p, w * p), mode="bilinear", align_corners=False)[..., :512, :512]
    full = gaussian_blur(full)
    img = full.amax(dim=(1, 2, 3))
    pix = F.adaptive_avg_pool2d(full, pix_res)[:, 0]
    return img.float().cpu().numpy(), pix.float().cpu().numpy()


def run(backbones, device: str, protocols=PROTOCOLS, seeds=SEEDS, smoke: bool = False, out_csv: Path | None = OUT_CSV,
        tokens: int | None = None):
    """tokens=None: native resolution (main table). tokens=T (ViTs): token-density control, input resized so the map
    is T x T (T=64 matches SAM2); rows get adapt `knn_frozen_tok{T}` and run_id `{bb}_knn_tok{T}_{protocol}_s{seed}`,
    and the bank stays on the CPU (nn_distance_grouped)."""
    if tokens is not None:
        return _run_tokens(backbones, device, tokens, protocols, seeds, smoke, out_csv)
    import torch
    import torch.nn.functional as F

    from backbones.frozen import load_frozen

    tests, labels, masks = test_set()
    if smoke:
        sel = list(range(6)) + list(range(len(tests) - 6, len(tests)))
        tests, labels, masks = [tests[i] for i in sel], labels[sel], [masks[i] for i in sel]
    mk = torch.from_numpy(np.stack([load_mask(m) for m in masks]).astype(np.float32))[:, None]
    pix_gt = (F.adaptive_avg_pool2d(mk, PIX_RES)[:, 0].numpy() >= 0.5)
    n_bank = 4 if smoke else BANK_IMAGES
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for bb in backbones:
        model, p = load_frozen(bb, device)
        t0 = time.perf_counter()
        test_f = patch_features(model, p, tests, device)
        print(f"{bb}: test features {tuple(test_f.shape)} ({time.perf_counter() - t0:.0f} s)", flush=True)
        for proto in protocols:
            pool = bank_pool(proto) if not (smoke and proto == "clean" and not DUP_CSV.is_file()) else \
                [q for q in sorted(TRAIN_DIR.glob("train_normal*.jpg"))]
            for seed in seeds:
                t1 = time.perf_counter()
                rng = np.random.default_rng(seed)
                bank = [pool[i] for i in sorted(rng.choice(len(pool), size=min(n_bank, len(pool)), replace=False))]
                bank_f = patch_features(model, p, bank, device)
                img, pix = maps_to_scores(score_maps(test_f, bank_f), p)
                del bank_f
                r = dict(run_id=f"{bb}_knn_{proto}_s{seed}", seed=seed, backbone=bb, adapt="knn_frozen", shot="full",
                         protocol=proto, n_bank_images=len(bank), n_test_normal=int((labels == 0).sum()),
                         n_test_abnormal=int((labels == 1).sum()), image_auroc=auroc(img, labels),
                         pixel_auroc=auroc(pix, pix_gt), gpu_s=round(time.perf_counter() - t1, 1), timestamp=stamp)
                rows.append(r)
                print(f"  {proto:8s} s{seed}: image AUROC {r['image_auroc']:.4f}  pixel AUROC {r['pixel_auroc']:.4f}  "
                      f"({r['gpu_s']:.0f} s)", flush=True)
        del model, test_f
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    _write_rows(rows, out_csv, smoke)
    return rows


def _test_inputs(smoke: bool):
    import torch
    import torch.nn.functional as F

    tests, labels, masks = test_set()
    if smoke:
        sel = list(range(6)) + list(range(len(tests) - 6, len(tests)))
        tests, labels, masks = [tests[i] for i in sel], labels[sel], [masks[i] for i in sel]
    mk = torch.from_numpy(np.stack([load_mask(m) for m in masks]).astype(np.float32))[:, None]
    return tests, labels, (F.adaptive_avg_pool2d(mk, PIX_RES)[:, 0].numpy() >= 0.5)


def _run_tokens(backbones, device: str, tokens: int, protocols, seeds, smoke: bool, out_csv: Path | None):
    """Token-density control: same bank / k / smoothing / scoring as run(), features at tokens x tokens."""
    import torch

    from backbones.frozen import load_frozen

    tests, labels, pix_gt = _test_inputs(smoke)
    n_bank = 4 if smoke else BANK_IMAGES
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tag = f"tok{int(tokens)}"
    rows = []
    for bb in backbones:
        model, p = load_frozen(bb, device, tokens=tokens)
        t0 = time.perf_counter()
        test_f, (h, w) = patch_rows(model, p, tests, device, out_device=device)
        print(f"{bb} [{tag}]: test tokens {tuple(test_f.shape)} = {len(tests)} x {h} x {w} ({time.perf_counter() - t0:.0f} s)", flush=True)
        for proto in protocols:
            pool = bank_pool(proto) if not (smoke and proto == "clean" and not DUP_CSV.is_file()) else \
                [q for q in sorted(TRAIN_DIR.glob("train_normal*.jpg"))]
            for seed in seeds:
                t1 = time.perf_counter()
                rng = np.random.default_rng(seed)
                bank = [pool[i] for i in sorted(rng.choice(len(pool), size=min(n_bank, len(pool)), replace=False))]
                bank_f, _ = patch_rows(model, p, bank, device, out_device="cpu")
                d = nn_distance_grouped(test_f, bank_f).view(len(tests), 1, h, w)
                img, pix = maps_to_scores(d, p)
                del bank_f, d
                r = dict(run_id=f"{bb}_knn_{tag}_{proto}_s{seed}", seed=seed, backbone=bb, adapt=f"knn_frozen_{tag}", shot="full",
                         protocol=proto, n_bank_images=len(bank), n_test_normal=int((labels == 0).sum()),
                         n_test_abnormal=int((labels == 1).sum()), image_auroc=auroc(img, labels),
                         pixel_auroc=auroc(pix, pix_gt), gpu_s=round(time.perf_counter() - t1, 1), timestamp=stamp)
                rows.append(r)
                print(f"  {proto:8s} s{seed}: image AUROC {r['image_auroc']:.4f}  pixel AUROC {r['pixel_auroc']:.4f}  "
                      f"({r['gpu_s']:.0f} s)", flush=True)
                _write_rows([r], out_csv, smoke)       # one row at a time: a long control run survives interruption
        del model, test_f
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return rows


def _write_rows(rows, out_csv: Path | None, smoke: bool) -> None:
    """Merge `rows` into out_csv (rows with the same run_id are replaced)."""
    if rows and out_csv is not None and not smoke:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        old = []
        if out_csv.exists():
            with open(out_csv, newline="", encoding="utf-8") as f:
                done = {r["run_id"] for r in rows}
                old = [r for r in csv.DictReader(f) if r["run_id"] not in done]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(old + rows)
        print(f"wrote {out_csv} ({len(old) + len(rows)} rows)", flush=True)


def main(argv=None) -> int:
    from backbones.frozen import FROZEN_BACKBONES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["dedup", "run"])
    ap.add_argument("--backbones", nargs="+", default=list(FROZEN_BACKBONES))
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="12 test images, 4-image bank, nothing written")
    ap.add_argument("--tokens", type=int, default=None,
                    help="token-density control: resize so ViT maps are T x T (64 = SAM2's grid); default native")
    a = ap.parse_args(argv)
    if a.mode == "dedup":
        dedup()
    else:
        run(a.backbones, a.device, a.protocols, a.seeds, a.smoke, tokens=a.tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
