"""Tests for adapt/encoder_ft.py on a tiny synthetic model (names mimic Segmentor: backbone.* / head.* with blocks)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from adapt import encoder_ft as ef  # noqa: E402


class Block(nn.Module):
    def __init__(self, c=4):
        super().__init__()
        self.lin = nn.Linear(c, c)
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(self.lin(x))


class LayerNorm2d(nn.Module):  # custom norm as in SAM2 (not an nn.LayerNorm subclass)
    def __init__(self, c=4):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c)); self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        return x * self.weight + self.bias


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.patch_embed = nn.Linear(4, 4)
        self.backbone.blocks = nn.ModuleList([Block() for _ in range(3)])
        self.backbone.bn = nn.BatchNorm1d(4)
        self.backbone.neck = nn.Sequential(nn.Linear(4, 4), LayerNorm2d())
        self.head = nn.Linear(4, 1)

    def forward(self, x):
        x = self.backbone.patch_embed(x)
        for b in self.backbone.blocks:
            x = b(x)
        x = self.backbone.neck(self.backbone.bn(x))
        return self.head(x)


def test_default_trains_encoder_and_head_freezes_nothing_else():
    m = ef.wrap(Toy())
    rep = ef.report(m)
    assert rep.trainable == rep.total and rep.by_group["frozen"] == 0
    assert rep.by_group["head"] == 5 and rep.by_group["norm"] == 3 * 8 + 8 + 8   # 3 LayerNorms + BN affine + custom LayerNorm2d


def test_last_n_blocks_and_freeze_patterns():
    cfg = ef.EncoderFTConfig(last_n_blocks=1, freeze_patterns=(r"patch_embed",), train_norm=True)
    m = ef.wrap(Toy(), cfg)
    g = m._encoder_ft_groups
    assert g["backbone.patch_embed.weight"] == "frozen"
    assert g["backbone.blocks.2.lin.weight"] == "encoder" and g["backbone.blocks.0.lin.weight"] == "frozen"
    assert g["backbone.blocks.0.norm.weight"] == "norm"          # norms of frozen blocks stay trainable
    assert g["head.weight"] == "head"
    assert g["backbone.neck.0.weight"] == "frozen" and g["backbone.neck.1.weight"] == "norm"   # no block index -> frozen (norm stays)
    assert not m.backbone.blocks[0].lin.weight.requires_grad and m.backbone.blocks[2].lin.weight.requires_grad
    cfg2 = ef.EncoderFTConfig(last_n_blocks=1, train_norm=False)
    g2 = ef.classify(Toy(), cfg2)
    assert g2["backbone.blocks.0.norm.weight"] == "frozen" and g2["backbone.blocks.2.norm.weight"] == "norm"   # train_norm only governs norms in FROZEN blocks


def test_frozen_bn_keeps_running_stats_in_train_mode():
    cfg = ef.EncoderFTConfig(encoder_patterns=(r"^backbone\.blocks\.",), train_norm=False)
    m = ef.wrap(Toy(), cfg)
    assert not m.backbone.bn.weight.requires_grad
    before = m.backbone.bn.running_mean.clone()
    m.train()
    m(torch.randn(8, 4) * 10 + 5)
    assert torch.equal(m.backbone.bn.running_mean, before)
    # a trainable BN does update
    m2 = ef.wrap(Toy())
    m2.train(); m2(torch.randn(8, 4) * 10 + 5)
    assert not torch.equal(m2.backbone.bn.running_mean, torch.zeros(4))


def test_param_groups_lrs_and_decay():
    cfg = ef.EncoderFTConfig(encoder_lr=1e-5, head_lr=1e-4, weight_decay=0.05)
    m = ef.wrap(Toy(), cfg)
    pgs = ef.param_groups(m, cfg)
    n = sum(len(g["params"]) for g in pgs)
    assert n == len(list(m.parameters()))
    lrs = {g["name"]: g["lr"] for g in pgs}
    assert lrs["head_wd0.05"] == 1e-4 and lrs["head_wd0"] == 1e-4 and lrs["encoder_wd0.05"] == 1e-5 and lrs["encoder_wd0"] == 1e-5
    torch.optim.AdamW(pgs)  # accepted by torch
    assert str(ef.report(m)).startswith("trainable ")


def test_wrap_raises_when_nothing_trains():
    with pytest.raises(ValueError):
        ef.wrap(Toy(), ef.EncoderFTConfig(encoder_patterns=(r"^nothing",), head_patterns=()))


def test_block_index():
    assert ef.block_index("image_encoder.trunk.blocks.11.attn.qkv.weight") == 11
    assert ef.block_index("backbone.layer3.0.conv1.weight") == 3
    assert ef.block_index("backbone.patch_embed.proj.weight") is None


def test_always_train_patterns_and_custom_norm_detection():
    cfg = ef.EncoderFTConfig(last_n_blocks=1, always_train_patterns=(r"^backbone\.neck\.",), train_norm=False)
    g = ef.classify(Toy(), cfg)
    assert g["backbone.neck.0.weight"] == "encoder" and g["backbone.neck.1.weight"] == "norm"   # neck trains despite last_n_blocks
    assert g["backbone.blocks.0.lin.weight"] == "frozen" and g["backbone.blocks.0.norm.weight"] == "frozen"
    # freeze_patterns beats always_train_patterns
    g2 = ef.classify(Toy(), ef.EncoderFTConfig(always_train_patterns=(r"neck",), freeze_patterns=(r"neck\.0",)))
    assert g2["backbone.neck.0.weight"] == "frozen" and g2["backbone.neck.1.weight"] == "norm"
    # custom norm detected by class name; disabling the name fallback makes it a plain encoder weight
    g3 = ef.classify(Toy(), ef.EncoderFTConfig(norm_name_re=""))
    assert g3["backbone.neck.1.weight"] == "encoder" and g3["backbone.blocks.0.norm.weight"] == "norm"
    assert ef.is_norm_module(nn.LayerNorm(4)) and ef.is_norm_module(LayerNorm2d()) and not ef.is_norm_module(nn.Linear(4, 4))
