"""adapt/linear_head.py — frozen encoder + linear (1x1 conv) head on patch features (frozen + linear head arm).

    model = build_segmentor("dinov2_vitb14")       # encoder frozen & kept in eval mode, head = Conv2d(C, 1, 1)
    logits = model(x)                               # (B, 1, H, W): head output bilinearly upsampled to input size

The same `FeatureSegmentor` is reused by adapt/lora.py (encoder with LoRA adapters, head identical), so the
linear-head and LoRA arms differ only in what is trainable inside the encoder. Trainable parameters of the
linear probe = C + 1 (768 + 1 for ViT-B), which is what the CSV `trainable_params` column reports.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbones.vit import build_features  # noqa: E402


class FeatureSegmentor(nn.Module):
    """encoder (B,C,h,w) -> 1x1 conv -> bilinear upsample to the input size. `freeze_encoder` keeps the encoder in
    eval mode and runs it under no_grad (linear probe); otherwise the encoder participates in backprop (LoRA)."""

    def __init__(self, encoder: nn.Module, embed_dim: int, freeze_encoder: bool, hidden: int = 0):
        super().__init__()
        self.encoder, self.freeze_encoder = encoder, freeze_encoder
        if hidden:   # optional small non-linear head (not used by the benchmark arms; kept for ablations)
            self.head = nn.Sequential(nn.Conv2d(embed_dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        else:
            self.head = nn.Conv2d(embed_dim, 1, 1)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()           # frozen encoder never switches to train mode (dropout/BN stats fixed)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                f = self.encoder(x)
        else:
            f = self.encoder(x)
        return F.interpolate(self.head(f.float() if self.freeze_encoder else f), size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_segmentor(backbone: str = "dinov2_vitb14", pretrained: bool = True, hidden: int = 0) -> FeatureSegmentor:
    enc = build_features(backbone, pretrained)
    return FeatureSegmentor(enc, enc.embed_dim, freeze_encoder=True, hidden=hidden)


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
