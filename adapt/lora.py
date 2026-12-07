"""adapt/lora.py — LoRA (peft) on the encoder's attention projections + the same 1x1 linear head.

    model = build_segmentor("dinov2_vitb14", rank=8)   # LoRA on every blocks.N.attn.{qkv,proj}; base weights frozen
    logits = model(x)

peft `LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0, target_modules=<regex>)` is injected into the encoder
with `inject_adapter_in_model` (no PeftModel wrapper, so state_dict / named_parameters keep the plain names;
LoRA tensors are the ones containing `lora_`). Trainable = LoRA A/B matrices + head. Rank 8 is the main setting,
16 the ablation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapt.linear_head import FeatureSegmentor, count_trainable  # noqa: E402,F401
from backbones.vit import build_features  # noqa: E402


def add_lora(encoder: nn.Module, rank: int = 8, alpha: int | None = None, dropout: float = 0.0,
             target_modules: str | list[str] | None = None) -> nn.Module:
    """Inject LoRA adapters in place; freezes every non-LoRA parameter of `encoder`. Returns the same module."""
    from peft import LoraConfig, inject_adapter_in_model

    targets = target_modules if target_modules is not None else getattr(encoder, "lora_targets", None)
    if targets is None:
        raise ValueError("encoder has no default LoRA targets; pass target_modules (regex over module names)")
    cfg = LoraConfig(r=rank, lora_alpha=alpha if alpha is not None else 2 * rank, lora_dropout=dropout,
                     target_modules=targets, bias="none")
    inject_adapter_in_model(cfg, encoder)
    n_lora = 0
    for n, p in encoder.named_parameters():
        is_lora = "lora_" in n
        p.requires_grad_(is_lora)
        n_lora += is_lora
    if n_lora == 0:
        raise ValueError(f"LoRA matched no modules for target_modules={targets!r}")
    return encoder


def build_segmentor(backbone: str = "dinov2_vitb14", rank: int = 8, alpha: int | None = None, dropout: float = 0.0,
                    pretrained: bool = True, target_modules=None) -> FeatureSegmentor:
    enc = add_lora(build_features(backbone, pretrained), rank, alpha, dropout, target_modules)
    return FeatureSegmentor(enc, enc.embed_dim, freeze_encoder=False)
