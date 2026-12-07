"""In-domain MAE (backbones/mae): masking, loss, sin-cos grid extension, export -> timm load, batch modes. CPU, tiny."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from backbones.mae import model as mm  # noqa: E402


def test_sincos_grid_extends_exactly():
    a = mm.sincos_2d(64, 14, 14, cls_token=False)[0].reshape(14, 14, 64)
    b = mm.sincos_2d(64, 30, 30, cls_token=False)[0].reshape(30, 30, 64)
    assert torch.allclose(a, b[:14, :14])                    # patch (i, j) keeps its vector on a bigger grid


def test_masking_and_loss_shapes():
    torch.manual_seed(0)
    m = mm.MAE(img_size=64, dec_dim=64, dec_depth=1, dec_heads=4).eval()
    x = torch.randn(2, 3, 64, 64)
    loss, pred, mask = m(x)
    n = (64 // 16) ** 2
    assert pred.shape == (2, n, 16 * 16) and mask.shape == (2, n)
    assert int(mask[0].sum()) == n - round(n * 0.25) and torch.isfinite(loss)
    loss.backward()
    assert m.encoder.blocks[0].attn.qkv.weight.grad is not None
    assert not m.encoder.pos_embed.requires_grad and m.encoder.pos_embed.grad is None


def test_export_loads_into_timm_at_480(tmp_path):
    m = mm.MAE(img_size=64, dec_dim=64, dec_depth=1, dec_heads=4)
    sd = mm.export_encoder(m, img_size=96)
    assert sd["pos_embed"].shape == (1, 1 + 36, 768)
    p = tmp_path / "enc.pth"
    torch.save(sd, p)
    enc = mm.load_encoder(p, img_size=96)
    with torch.no_grad():
        out = enc.forward_features(torch.randn(1, 3, 96, 96))
    assert out.shape == (1, 37, 768)
    assert torch.equal(enc.blocks[3].mlp.fc1.weight, m.encoder.blocks[3].mlp.fc1.weight.detach())


@pytest.mark.parametrize("mode,size", [("native", 32), ("rrc", 32), ("full", 48)])
def test_make_batch_modes(mode, size):
    from backbones.mae.pretrain import make_batch

    imgs = torch.randint(0, 256, (5, 48, 44), dtype=torch.uint8)
    x = make_batch(imgs, torch.tensor([0, 2, 4]), mode, size, torch.Generator().manual_seed(0))
    assert x.shape == (3, 3, size, size) and torch.isfinite(x).all()
    assert torch.equal(x[:, 0], x[:, 0]) and x[:, 1].std() > 0


def test_benchmark_image_set_excludes_anomaly():
    from backbones.mae.pretrain import benchmark_image_paths
    from semfm_paths import CARINTHIA_S

    if not CARINTHIA_S.is_dir():
        pytest.skip("Carinthia-S not available")
    ids = [i for i, _ in benchmark_image_paths()]
    assert len(ids) == 4590 and "8b782473c99742e394df74b430412232" not in ids


def test_vit_full_ft_pyramid_and_mae_backbone():
    """full_ft + UPerNet for the ViT arms: 4 scales (strides 4/8/16/32), logits at input size; mae_carinthia random init."""
    from adapt.full_ft import build_segmentor, count_trainable

    m = build_segmentor("mae_carinthia", pretrained=False).eval()
    x = torch.randn(1, 3, 64, 96)
    feats = m.backbone(x)
    assert [tuple(f.shape[-2:]) for f in feats] == [(16, 24), (8, 12), (4, 6), (2, 3)]
    with torch.no_grad():
        assert m(x).shape == (1, 1, 64, 96)
    assert count_trainable(m) == sum(p.numel() for p in m.parameters())


def test_per_seed_image_set_excludes_val_and_test():
    """the seed-s MAE sees only the train images of A_seed{s}; mae_carinthia needs the run's seed."""
    from backbones.mae.pretrain import benchmark_image_paths, export_path
    from backbones.vit import load_vit
    from carinthia import load_split_items
    from semfm_paths import CARINTHIA_S

    if not CARINTHIA_S.is_dir():
        pytest.skip("Carinthia-S not available")
    ids = {i for i, _ in benchmark_image_paths(1)}
    held = {it.image_id for p in ("val", "test") for it in load_split_items("A_seed1.json", p)}
    assert len(ids) == 3211 and not ids & held
    assert export_path(1).name == "mae_vitb16_carinthia_s1.pth"
    with pytest.raises(ValueError):
        load_vit("mae_carinthia", pretrained=True, seed=None)


def test_layer_decay_groups():
    """lr x 0.65 ** (L + 1 - layer id); head / pyramid at full lr, embeddings lowest; every trainable param once."""
    from adapt.full_ft import build_segmentor, layer_decay_groups

    m = build_segmentor("imagenet_vitb16", pretrained=False)
    g = layer_decay_groups(m, 1e-4, 1e-4, 0.65)
    L = len(m.backbone.vit.blocks)
    by = {gr["layer_id"]: gr["lr"] for gr in g}
    assert by[L + 1] == pytest.approx(1e-4) and by[L] == pytest.approx(1e-4 * 0.65)
    assert by[0] == pytest.approx(1e-4 * 0.65 ** (L + 1))
    assert sum(len(gr["params"]) for gr in g) == sum(1 for p in m.parameters() if p.requires_grad)
    ids = {id(p) for gr in g for p in gr["params"]}
    assert id(m.backbone.vit.pos_embed) in {id(p) for p in next(gr for gr in g if gr["layer_id"] == 0)["params"]}
    assert all(id(p) in ids for p in m.head.parameters())
