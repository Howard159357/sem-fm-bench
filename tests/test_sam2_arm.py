"""SAM2 arm (backbones/sam2.py): prompts, forward contract, adapters, ablation flags. CPU, random Hiera-T at 256²."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
pytest.importorskip("sam2")
from backbones import sam2 as bs  # noqa: E402

S = 256


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return bs.load_sam2(pretrained=False, cfg_name=bs.SAM2_CFG_TINY, image_size=S)


def _seg(tiny, **kw):
    return bs.SAM2Segmentor(tiny, image_size=S, **kw)


def test_extreme_points_find_planted_peaks():
    img = torch.zeros(1, 1, 96, 128)
    for y, x in ((20, 30), (70, 100), (50, 60)):
        img[0, 0, y - 2:y + 3, x - 2:x + 3] = 1.0
    pts = bs.extreme_points(img, 3, "bright", nms_px=10)
    assert tuple(pts.shape) == (1, 3, 2)
    found = {(int(round(p[1].item())), int(round(p[0].item()))) for p in pts[0]}       # (y, x)
    assert found == {(20, 30), (70, 100), (50, 60)}
    dark = bs.extreme_points(-img, 3, "dark", nms_px=10)
    assert {(int(p[1]), int(p[0])) for p in dark[0]} == found


def test_oracle_points_inside_mask_and_empty_fallback():
    m = torch.zeros(2, 1, 64, 64, dtype=torch.bool)
    m[0, 0, 10:40, 20:50] = True
    coords, labels = bs.oracle_points(m, 5)
    assert labels[0].tolist() == [1] * 5 and labels[1].tolist() == [-1] * 5      # second image: empty mask -> no prompt
    for x, y in coords[0].tolist():
        assert 12 <= y <= 37 and 22 <= x <= 47                                     # eroded by 2 px


def test_forward_shapes_all_prompts(tiny):
    x = torch.randn(2, 3, 96, 112)
    for prompt in ("bright", "dark", "none"):
        seg = _seg(tiny, prompt=prompt, n_points=3).eval()
        with torch.no_grad():
            y = seg(x)
        assert tuple(y.shape) == (2, 1, 96, 112) and torch.isfinite(y).all()
    seg = _seg(tiny, prompt="oracle", n_points=3).eval()
    assert seg.needs_mask
    mask = torch.zeros(2, 1, 96, 112); mask[:, :, 30:60, 40:80] = 1
    with torch.no_grad():
        y1 = seg(x, mask=mask); y0 = seg(x)                                        # no mask -> falls back to no prompt
    assert tuple(y1.shape) == (2, 1, 96, 112) and not torch.allclose(y0, y1)
    with pytest.raises(ValueError):
        _seg(tiny, prompt="boxes")


def test_adapters_trainable_sets(tiny):
    kw = dict(pretrained=False, cfg_name=bs.SAM2_CFG_TINY, image_size=S)
    m, g, rep = bs.build_segmentor("zero_shot", **kw)
    assert g is None and rep["trainable"] == 0 and not any(p.requires_grad for p in m.parameters())

    m, g, rep = bs.build_segmentor("encoder_ft", **kw)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all(n.startswith("sam.image_encoder.") for n in names)
    assert not any(n.startswith(("sam.sam_mask_decoder.", "sam.sam_prompt_encoder.", "sam.memory")) for n in names)
    assert len(g) == 2 and {gr["lr"] for gr in g} == {1e-5} and rep["head"] == 0
    full_enc = rep["trainable"]

    m, g, rep = bs.build_segmentor("encoder_ft", last_n_blocks=2, **kw)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    blocks = {int(n.split(".blocks.")[1].split(".")[0]) for n in names if ".blocks." in n and "norm" not in n}
    n_blocks = len(m.sam.image_encoder.trunk.blocks)
    assert blocks == {n_blocks - 2, n_blocks - 1} and rep["trainable"] < full_enc
    assert any(".neck." in n for n in names) and any("pos_embed" in n for n in names)   # always-train parts

    m, g, rep = bs.build_segmentor("encoder_ft", encoder_frozen=True, train_decoder=True, **kw)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all(n.startswith("sam.sam_mask_decoder.") for n in names) and rep["encoder"] == 0
    assert {gr["lr"] for gr in g} == {1e-4}
    with pytest.raises(ValueError):
        bs.build_segmentor("encoder_ft", encoder_frozen=True, **kw)                 # nothing left to train

    m, g, rep = bs.build_segmentor("lora", rank=2, **kw)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ".attn." in n and n.startswith("sam.image_encoder.trunk.blocks.") for n in names)
    assert len(g) == 1 and rep["trainable"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    x = torch.randn(1, 3, 64, 80)
    m.train()
    m(x).sum().backward()
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad)


def test_grad_checkpoint_same_output(tiny):
    x = torch.randn(1, 3, 64, 80)
    a = _seg(tiny, grad_checkpoint=False).eval()
    with torch.no_grad():
        ya = a(x)
    b = _seg(tiny, grad_checkpoint=True).eval()
    assert all(getattr(blk, "_ckpt_wrapped", False) for blk in tiny.image_encoder.trunk.blocks)
    with torch.no_grad():
        yb = b(x)
    assert torch.allclose(ya, yb, atol=1e-5)


def test_variant_tags():
    assert bs.variant_of("encoder_ft") == "" and bs.variant_of("zero_shot") == "" and bs.variant_of("lora") == ""
    assert bs.variant_of("zero_shot", prompt="none") == "" and bs.variant_of("zero_shot", prompt="bright") == "p-bright"
    assert bs.variant_of("encoder_ft", last_n_blocks=4, train_decoder=True) == "last4+dec"
    assert bs.variant_of("encoder_ft", encoder_frozen=True, train_decoder=True) == "enc-frozen+dec"
    assert bs.variant_of("encoder_ft", prompt="oracle", train_prompt_encoder=True) == "p-oracle+pe"
