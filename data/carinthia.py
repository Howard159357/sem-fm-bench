"""data/carinthia.py — Carinthia-S items and torch Dataset built from data/index_carinthia_s.csv + data/splits/*.json.

Every experiment loads images/masks through here so the shared rules (right crop, mask >= 128, reflect pad, see
data/preprocess.py) are applied exactly once.

    items = load_split_items("A_seed0.json", "train")          # list of Item(image_id, cls, image_path, mask_path)
    ds = CarinthiaSeg(items, pad_multiple=16, train=True)       # -> dict(image (3,H,W) float, mask (1,H,W) float,
                                                                #          valid (1,H,W) bool, cls, id)
k-shot: `kshot_items("kshot_A_seed0.json", k=4, sample_seed=1)` -> items of that shot set (nested, see make_splits).

RAM cache (`cache=True`): the decoded, right-cropped uint8 image and the binarised mask of every
item are read once at construction and kept in memory (4,590 x 476x480 x (1 + 1) bytes ~ 2.1 GB for all splits;
~1.5 GB for the train split). Augmentation and padding still happen per sample, so with a fixed seed the cached
and uncached datasets yield bit-identical tensors (tests/test_carinthia_loader.py). With the cache, JPEG decoding
leaves the DataLoader workers, so `num_workers=0` is enough and the Windows per-worker commit (~2.4 GB) is avoided.
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from semfm_paths import CARINTHIA_S  # noqa: E402
import preprocess as pp  # noqa: E402

INDEX = HERE / "index_carinthia_s.csv"
SPLITS = HERE / "splits"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class Item:
    image_id: str
    cls: str
    image_path: Path
    mask_path: Path


def load_index(path: Path = INDEX, root: Path = CARINTHIA_S) -> dict[str, Item]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["image"]: Item(r["image"], str(r["cls"]), root / r["image_path"], root / r["mask"]) for r in rows}


def load_split(name: str, splits_dir: Path = SPLITS) -> dict:
    p = Path(name) if Path(name).is_file() else splits_dir / name
    return json.loads(p.read_text(encoding="utf-8"))


def load_split_items(split_name: str, part: str, index: dict[str, Item] | None = None) -> list[Item]:
    """`part` in train / val / test (split A) or train / val / test_known / test_unknown (split B)."""
    index = index or load_index()
    return [index[r["image"]] for r in load_split(split_name)[part]]


def kshot_items(kshot_name: str, k: int, sample_seed: int, index: dict[str, Item] | None = None) -> list[Item]:
    index = index or load_index()
    shots = load_split(kshot_name)["shots"][str(k)][str(sample_seed)]
    return [index[i] for ids in shots.values() for i in ids]


def to_tensor_image(img_u8: np.ndarray, normalize: bool = True) -> np.ndarray:
    """uint8 (H, W) -> float32 (3, H, W), ImageNet-normalized by default."""
    x = img_u8.astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, axis=0)
    if normalize:
        x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return x


def load_pair(it: Item) -> tuple[np.ndarray, np.ndarray]:
    """(image uint8 (H, W) right-cropped, mask bool (H, W) with the >= 128 rule) — the single decode path."""
    return pp.load_image(it.image_path), pp.load_mask(it.mask_path)


class CarinthiaSeg:
    """Minimal torch-compatible Dataset (implements __len__/__getitem__; no torch import needed to build it)."""

    def __init__(self, items: list[Item], pad_multiple: int | None = 16, train: bool = False, seed: int = 0,
                 normalize: bool = True, cache: bool = False):
        self.items, self.pad_multiple, self.train, self.normalize = list(items), pad_multiple, train, normalize
        self.rng = np.random.default_rng(seed)
        self._cache: list[tuple[np.ndarray, np.ndarray]] | None = None
        if cache:
            self._cache = [load_pair(it) for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def cache_bytes(self) -> int:
        return 0 if self._cache is None else sum(a.nbytes + b.nbytes for a, b in self._cache)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        img, mask = self._cache[i] if self._cache is not None else load_pair(it)
        if self.train:  # flips + 90-degree rotations only (SEM defects have no canonical orientation)
            if self.rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if self.rng.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = int(self.rng.integers(4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
        valid = np.ones(img.shape, bool)
        if self.pad_multiple:
            # Pad to a SQUARE multiple of pad_multiple (480 for p=16/32, 490 for p=14) so that 90-degree rotations of
            # the 480x476 crop collate into one batch; reflect for the image (no dark border re-created), zeros for
            # the target and False for `valid` outside the original pixels.
            m = int(self.pad_multiple)
            h, w = img.shape
            t = -(-max(h, w) // m) * m
            ph, pw = t - h, t - w
            img = pp.pad_to_multiple(np.pad(img, [(0, ph), (0, pw)], mode="reflect"), m)[0] if (ph or pw) else img
            mask = np.pad(mask, [(0, ph), (0, pw)])
            valid = np.pad(valid, [(0, ph), (0, pw)])
        import torch

        return {"image": torch.from_numpy(to_tensor_image(img, self.normalize)),
                "mask": torch.from_numpy(mask.astype(np.float32))[None],
                "valid": torch.from_numpy(valid)[None], "cls": it.cls, "id": it.image_id}
