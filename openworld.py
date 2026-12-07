"""openworld.py — open-world discovery on Carinthia-S with FROZEN features.

    python openworld.py extract --device cuda               # GPU: mean-patch embeddings of the 4,590 images per backbone
    python openworld.py cluster                             # CPU: k-means / silhouette -> results/raw_csv/openworld.csv
    python openworld.py extract --device cpu --limit 16     # smoke test

Protocol (every choice is a flag or a constant here):
  feature    L2-normalised mean over patch tokens of the frozen backbone (backbones/frozen.py), images right-cropped
             and cropped by 3 rows at the top and bottom (CROP_ROWS; 0 is kept as a supplementary result).
  baseline   "row_mean_intensity": the per-row mean grey value (standardised) — a feature that only sees the brightness
             profile, to show how much of the clustering a trivial shortcut already explains (shortcut check).
  eval sets  all        all 4,590 benchmark images (4,591 minus the annotation anomaly, as in every split), 6 classes (comparable with Sci Rep 2026, NMI 0.20; H3)
             balanced   at most BALANCED_PER_CLASS images per class, drawn with the seed (class 3 dominates `all`)
             B_unknown-<c>  split B round c: test_known + test_unknown (leave-one-class-out, classes 3 / 4 / 6)
  clustering k-means with k = number of classes present (n_init 10, seed 0/1/2) -> NMI (arithmetic) and ARI;
             class-count estimate = argmax of the silhouette over k = 2..10 (silhouette on <= 2,000 sampled images),
             k_err = k_est - k_true; B rounds also report `unknown_recall` = share of the unknown class that lands in
             clusters whose majority is the unknown class.
Features are cached in $RUNS/features/ (never in the repo); one CSV row per (backbone, eval set, crop, seed).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from semfm_paths import RUNS, WEIGHTS  # noqa: E402

import os  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf_cache"))

FEAT_DIR = RUNS / "features"
OUT_CSV = REPO / "results" / "raw_csv" / "openworld.csv"
CROP_ROWS = (3, 0)                       # 3 = main, 0 = supplementary
BALANCED_PER_CLASS = 100
SEEDS = (0, 1, 2)
K_RANGE = range(2, 11)
SIL_SAMPLE = 2000
B_ROUNDS = ("3", "4", "6")
ROW_BASELINE = "row_mean_intensity"
COLS = ["run_id", "seed", "backbone", "adapt", "shot", "eval_set", "crop_rows", "feature", "n_images", "k_true",
        "nmi", "ari", "k_est", "k_err", "unknown_recall", "timestamp"]


def feat_path(backbone: str, crop: int) -> Path:
    return FEAT_DIR / f"carinthia_{backbone}_crop{crop}.npz"


# --------------------------------------------------------------------------- images
def benchmark_items() -> list:
    """The 4,590 benchmark images: the Carinthia-S index minus data/annotation_anomalies.csv (the
    same exclusion as every split; class 6 -> 226 images), sorted by id."""
    from carinthia import load_index
    from make_splits import read_exclusions

    excl = read_exclusions(REPO / "data" / "annotation_anomalies.csv")
    return sorted((it for it in load_index().values() if it.image_id not in excl), key=lambda it: it.image_id)


# --------------------------------------------------------------------------- extraction (GPU)
def extract(backbones, device: str, crops=CROP_ROWS, limit: int | None = None, batch: int = 16) -> None:
    import torch

    from backbones.frozen import feature_map, load_frozen, mean_embedding, prepare
    import preprocess as pp

    items = benchmark_items()
    if limit:
        items = items[:limit]
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    imgs = None
    for bb in backbones:
        t0 = time.perf_counter()
        model, p = load_frozen(bb, device)
        for crop in crops:
            out = feat_path(bb, crop) if not limit else FEAT_DIR / f"smoke_carinthia_{bb}_crop{crop}.npz"
            if out.exists() and not limit:
                print(f"skip {out.name} (exists)"); continue
            if imgs is None:
                imgs = [pp.load_image(it.image_path) for it in items]
            embs = []
            for i in range(0, len(items), batch):
                x = torch.stack([prepare(a, p, crop) for a in imgs[i:i + batch]]).to(device)
                embs.append(mean_embedding(feature_map(model, x)).cpu().numpy().astype(np.float32))
            e = np.concatenate(embs)
            np.savez(out, image=np.array([it.image_id for it in items]), cls=np.array([it.cls for it in items]), emb=e)
            print(f"{bb} crop{crop}: {e.shape} -> {out.name} ({time.perf_counter() - t0:.0f} s)", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def row_mean_features(crop: int, limit: int | None = None) -> Path:
    """Per-row mean grey value of every image (CPU), standardised per row position, L2-normalised."""
    import preprocess as pp

    out = FEAT_DIR / f"carinthia_{ROW_BASELINE}_crop{crop}.npz"
    if out.exists() and not limit:
        return out
    items = benchmark_items()[:limit]
    prof = []
    for it in items:
        a = pp.load_image(it.image_path).astype(np.float32)
        a = a[crop:a.shape[0] - crop] if crop else a
        prof.append(a.mean(axis=1))
    x = np.stack(prof)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    if not limit:
        np.savez(out, image=np.array([it.image_id for it in items]), cls=np.array([it.cls for it in items]), emb=x.astype(np.float32))
    return out


# --------------------------------------------------------------------------- clustering (CPU)
def eval_sets(ids: np.ndarray, cls: np.ndarray, seed: int) -> dict[str, tuple[np.ndarray, str | None]]:
    """name -> (row indices into the feature matrix, unknown class or None)."""
    from carinthia import load_split

    pos = {i: n for n, i in enumerate(ids)}
    sets = {"all": (np.arange(len(ids)), None)}
    rng = np.random.default_rng(seed)
    bal = []
    for c in sorted(set(cls)):
        idx = np.flatnonzero(cls == c)
        bal.extend(rng.choice(idx, size=min(BALANCED_PER_CLASS, len(idx)), replace=False))
    sets["balanced"] = (np.sort(np.array(bal)), None)
    for u in B_ROUNDS:
        sp = load_split(f"B_unknown-{u}_seed0.json")
        rows = [pos[r["image"]] for part in ("test_known", "test_unknown") for r in sp[part] if r["image"] in pos]
        sets[f"B_unknown-{u}"] = (np.array(sorted(rows)), u)
    return sets


def cluster_scores(x: np.ndarray, y: np.ndarray, seed: int, unknown: str | None = None) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

    k_true = len(set(y))
    lab = KMeans(n_clusters=k_true, n_init=10, random_state=seed).fit_predict(x)
    r = dict(n_images=len(y), k_true=k_true, nmi=normalized_mutual_info_score(y, lab), ari=adjusted_rand_score(y, lab))
    sil = {}
    for k in K_RANGE:
        if k >= len(y):
            break
        lk = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(x)
        sil[k] = silhouette_score(x, lk, sample_size=min(SIL_SAMPLE, len(y)), random_state=seed)
    r["k_est"] = max(sil, key=sil.get)
    r["k_err"] = r["k_est"] - k_true
    if unknown is not None:
        hit = 0
        for c in set(lab):
            m = lab == c
            vals, cnt = np.unique(y[m], return_counts=True)
            if vals[np.argmax(cnt)] == unknown:
                hit += int((y[m] == unknown).sum())
        r["unknown_recall"] = hit / max(int((y == unknown).sum()), 1)
    else:
        r["unknown_recall"] = ""
    return r


def cluster(backbones, crops=CROP_ROWS, seeds=SEEDS, out_csv: Path = OUT_CSV) -> list[dict]:
    rows = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for bb in list(backbones) + [ROW_BASELINE]:
        for crop in crops:
            p = row_mean_features(crop) if bb == ROW_BASELINE else feat_path(bb, crop)
            if not p.exists():
                print(f"missing {p.name} - run `python openworld.py extract` first"); continue
            d = np.load(p)
            x, y, ids = d["emb"], d["cls"].astype(str), d["image"].astype(str)
            for seed in seeds:
                for name, (idx, unk) in eval_sets(ids, y, seed).items():
                    t = time.perf_counter()
                    s = cluster_scores(x[idx], y[idx], seed, unk)
                    rows.append(dict(run_id=f"{bb}_{name}_crop{crop}_s{seed}", seed=seed, backbone=bb, adapt="frozen_kmeans",
                                     shot="none", eval_set=name, crop_rows=crop,
                                     feature="row_mean" if bb == ROW_BASELINE else "mean_patch", timestamp=stamp, **s))
                    print(f"{bb:18s} crop{crop} s{seed} {name:12s} n={s['n_images']:4d} NMI {s['nmi']:.3f} ARI {s['ari']:.3f} "
                          f"k_est {s['k_est']} ({time.perf_counter() - t:.0f} s)", flush=True)
    if rows and out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
        print(f"wrote {out_csv.relative_to(REPO)} ({len(rows)} rows)")
    return rows


def main(argv=None) -> int:
    from backbones.frozen import FROZEN_BACKBONES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "cluster"])
    ap.add_argument("--backbones", nargs="+", default=list(FROZEN_BACKBONES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crops", nargs="+", type=int, default=list(CROP_ROWS))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N images only, cache not written")
    a = ap.parse_args(argv)
    if a.mode == "extract":
        extract(a.backbones, a.device, a.crops, a.limit)
    else:
        cluster(a.backbones, a.crops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
