"""SAM2 as a frozen MIIC anomaly backbone (backbones/frozen.SAM2NeckFeatures + anomaly_miic scoring).
CPU, random Hiera-T at a 256 frame (the real run uses Hiera-L at 1024: 64 x 64 tokens, p = 8)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
pytest.importorskip("sam2")
import anomaly_miic as am  # noqa: E402
from backbones import frozen as fz  # noqa: E402
from backbones import sam2 as bs  # noqa: E402

S = 256


@pytest.fixture(scope="module")
def neck():
    torch.manual_seed(0)
    return fz.SAM2NeckFeatures(bs.load_sam2(pretrained=False, cfg_name=bs.SAM2_CFG_TINY, image_size=S), S).eval()


def test_sam2_registered_outside_default_backbones():
    assert fz.SAM2_FROZEN == "sam2_hiera_l" and fz.SAM2_FROZEN not in fz.FROZEN_BACKBONES
    assert 512 * 16 // fz.SAM2_FROZEN_SIZE == 8          # p returned by load_frozen: 64 tokens x 8 px = 512


def test_neck_features_are_the_decoder_embedding(neck):
    x = torch.stack([fz.prepare(np.random.default_rng(i).integers(0, 255, (512, 512), dtype=np.uint8), 8) for i in range(2)])
    f = fz.feature_map(neck, x)
    assert f.shape == (2, 256, S // 16, S // 16) and f.dtype == torch.float32
    with torch.no_grad():                                 # same tensor SAM2Segmentor hands to the mask decoder (minus no_mem_embed)
        xs = torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        _, feats, _, sizes = neck.sam._prepare_backbone_features(neck.sam.forward_image(xs))
        emb = feats[-1].permute(1, 2, 0).reshape(2, -1, *sizes[-1])
    assert torch.allclose(f, emb, atol=1e-5)


def test_sam2_anomaly_scoring_end_to_end(neck):
    """Same kNN path as the ViT arms: a bank of normal images, a test image with a planted defect scores higher."""
    rng = np.random.default_rng(0)
    base = (rng.random((512, 512)) * 40 + 100).astype(np.uint8)
    normals = [np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8) for _ in range(3)]
    defect = normals[0].copy(); defect[200:260, 300:360] = 255
    p = 512 * 16 // S                                     # 32 at a 256 frame (8 at 1024)
    feat = lambda imgs: fz.feature_map(neck, torch.stack([fz.prepare(a, p) for a in imgs])).half()  # noqa: E731
    bank, test = feat(normals[1:]), feat([normals[0], defect])
    img, pix = am.maps_to_scores(am.score_maps(test, bank), p, pix_res=64)
    assert img.shape == (2,) and pix.shape == (2, 64, 64)
    assert img[1] > img[0]
    gt = np.zeros((2, 64, 64), bool); gt[1, 25:32, 37:45] = True
    assert am.auroc(pix, gt) > 0.9


# --------------------------------------------------------------------------- token-density control (--tokens 64)
def test_nn_distance_grouped_is_bit_identical():
    g = torch.Generator().manual_seed(1)
    t = torch.randn(300, 32, generator=g).half()
    b = torch.randn(1000, 32, generator=g).half()
    ref = am.nn_distance(t, b, chunk_b=128)
    assert torch.equal(am.nn_distance_grouped(t, b, group=256, chunk_b=128), ref)
    with pytest.raises(ValueError):
        am.nn_distance_grouped(t, b, group=200, chunk_b=128)


def test_patch_rows_order_matches_score_maps(tmp_path):
    from PIL import Image

    class Fake(torch.nn.Module):            # deterministic (B, 5, 4, 4) map from the input
        def forward(self, x):
            return torch.nn.functional.avg_pool2d(x, 8).repeat(1, 2, 1, 1)[:, :5]

    paths = []
    for i in range(3):
        q = tmp_path / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (32, 32), dtype=np.uint8)).save(q)
        paths.append(q)
    rows, (h, w) = am.patch_rows(Fake(), 8, paths, "cpu", out_device="cpu", batch=2)
    f = am.patch_features(Fake(), 8, paths, "cpu")
    assert (h, w) == (4, 4) and torch.equal(rows, f.permute(0, 2, 3, 1).reshape(-1, 5))
    bank = rows[:16]
    assert torch.equal(am.nn_distance_grouped(rows, bank, group=8, chunk_b=8).view(3, 1, h, w), am.score_maps(f, f[:1]))


def test_load_frozen_tokens_resizes_vit():
    m, p = fz.load_frozen("imagenet_vitb16", "cpu", pretrained=False, tokens=8)
    assert p == 64 and isinstance(m, fz.ResizedInput) and m.size == 8 * 16
    x = fz.prepare(np.zeros((512, 512), np.uint8), p)[None]
    assert fz.feature_map(m, x).shape == (1, 768, 8, 8)
    _, p_native = fz.load_frozen("imagenet_vitb16", "cpu", pretrained=False)
    assert p_native == 16
    with pytest.raises(ValueError):
        fz.load_frozen("sam2_hiera_l", "cpu", pretrained=False, tokens=32)
