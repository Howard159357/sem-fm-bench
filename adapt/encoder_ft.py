"""adapt/encoder_ft.py — "encoder-only fine-tuning": train the image encoder, freeze everything else.

Interface frozen 2026-11-01: the sibling SAM2-CD project imports this module unchanged (SAM2 arm: encoder-only
fine-tuning, AdamW 1e-5, decoder frozen). Signatures, field names and the in-place semantics below are stable; implementation
details may change. Everything is name-based (regex over `named_parameters()`), so it works for any nn.Module —
timm CNN/ViT, DINOv2/v3, SAM2 (image_encoder / sam_prompt_encoder / sam_mask_decoder / memory_*) — without
importing the model's class.

    from adapt.encoder_ft import EncoderFTConfig, wrap, report, param_groups

    cfg = EncoderFTConfig(encoder_patterns=(r"^image_encoder\\.",), head_patterns=(r"^head\\.",),
                          last_n_blocks=None, encoder_lr=1e-5, head_lr=1e-4)
    model = wrap(model, cfg)                  # in place: sets requires_grad, puts frozen BN/LN in eval mode
    rep = report(model)                       # TrainableReport(trainable, total, by_group) -> CSV `trainable_params`
    opt = torch.optim.AdamW(param_groups(model, cfg))

Semantics
---------
* A parameter is TRAINED iff its name matches an `encoder_patterns` entry (and, when `last_n_blocks` is set, it
  belongs to one of the last N transformer blocks of that encoder, see `block_index`) or matches `head_patterns`
  or — when `train_norm` is True — is a normalisation affine (LayerNorm/BatchNorm/GroupNorm weight or bias)
  inside a FROZEN part of the encoder (norm affines inside trained blocks / always-train parts always train and
  are still labelled "norm" in the report). Everything else is FROZEN (`requires_grad=False`). Default: nothing matches -> whole model
  frozen, which is the safe failure mode; `wrap` raises if the result has zero trainable parameters.
* `freeze_bn_stats=True` keeps frozen BatchNorm layers' running statistics fixed (eval mode) even when the model
  is in train mode; `wrap` installs a forward pre-hook for that, so callers keep using `model.train()`.
* `param_groups` returns two AdamW groups: encoder (lr `encoder_lr`, wd `weight_decay`) and head (lr `head_lr`);
  norm affines and biases get `weight_decay=0` when `no_decay_norm_bias` is True. Decoder/prompt parameters are
  never in a group (frozen).
* `always_train_patterns` are trained regardless of `last_n_blocks` (e.g. SAM2's FPN neck `image_encoder.neck.` and
  `pos_embed`, which carry no block index and would otherwise be frozen when only the last N blocks train).
* Norm layers are recognised by type (`NORM_TYPES`) OR by class name matching `NORM_NAME_RE` (default `Norm`), so
  custom classes such as SAM2's `LayerNorm2d` count as norm affines for `train_norm` / `no_decay_norm_bias`.
* `report().by_group` has keys "encoder", "head", "norm", "frozen" with parameter counts, so SEM-FM-Bench and SAM2-CD write the
  same `trainable_params` and the same breakdown into their CSVs.
* Nothing here touches the forward pass or loss; LoRA lives in adapt/lora.py, the linear probe in
  adapt/linear_head.py, full fine-tuning in adapt/full_ft.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import torch
import torch.nn as nn

NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.LayerNorm, nn.GroupNorm)
NORM_NAME_RE = r"Norm"   # class-name fallback: SAM2 LayerNorm2d, timm LayerNorm2d/RmsNorm, ... (nn.Module subclasses with affine params)

# Default name patterns per backbone family (regex on `named_parameters()` names). SAM2-CD passes its own for SAM2.
ENCODER_PATTERNS = {
    "timm_features": (r"^backbone\.",),                         # adapt/full_ft.Segmentor: backbone.* / head.*
    "sam2": (r"^image_encoder\.",),                             # sam2.modeling.sam2_base.SAM2Base
    "dinov2": (r"^backbone\.",), "dinov3": (r"^backbone\.",), "clip": (r"^backbone\.",),
}
HEAD_PATTERNS = {"timm_features": (r"^head\.",), "sam2": (), "dinov2": (r"^head\.",), "dinov3": (r"^head\.",), "clip": (r"^head\.",)}
# Parts of the encoder with no block index that must stay trainable when `last_n_blocks` is used.
ALWAYS_TRAIN_PATTERNS = {"timm_features": (), "sam2": (r"^image_encoder\.neck\.", r"^image_encoder\.trunk\.pos_embed"),
                         "dinov2": (), "dinov3": (), "clip": ()}
# Regex with one group capturing the block index, used by `last_n_blocks`; first match wins.
BLOCK_PATTERNS = (r"\.blocks\.(\d+)\.", r"\.layers\.(\d+)\.", r"\.layer(\d+)\.", r"\.stages\.(\d+)\.")


@dataclass(frozen=True)
class EncoderFTConfig:
    """What to train. All pattern fields are tuples of regexes matched with `re.search` on parameter names."""

    encoder_patterns: tuple[str, ...] = ENCODER_PATTERNS["timm_features"]
    head_patterns: tuple[str, ...] = HEAD_PATTERNS["timm_features"]
    freeze_patterns: tuple[str, ...] = ()        # always frozen, even if an encoder pattern matches (e.g. patch embed)
    always_train_patterns: tuple[str, ...] = ()  # trained regardless of last_n_blocks (SAM2 neck / pos_embed); freeze_patterns wins
    last_n_blocks: int | None = None             # None = whole encoder; N = only the last N blocks (+ norm if train_norm)
    train_norm: bool = True                      # norm affines inside the encoder stay trainable (common SAM/ViT practice)
    norm_name_re: str = NORM_NAME_RE             # class-name fallback for custom norm layers (SAM2 LayerNorm2d)
    freeze_bn_stats: bool = True                 # frozen BatchNorm keeps running stats (eval mode under model.train())
    encoder_lr: float = 1e-5                     # AdamW 1e-5 for the SAM2 encoder
    head_lr: float = 1e-4
    weight_decay: float = 1e-4
    no_decay_norm_bias: bool = True
    block_patterns: tuple[str, ...] = BLOCK_PATTERNS


@dataclass
class TrainableReport:
    trainable: int
    total: int
    by_group: dict[str, int] = field(default_factory=dict)       # encoder / head / norm / frozen
    trainable_names: list[str] = field(default_factory=list)

    @property
    def fraction(self) -> float:
        return self.trainable / max(self.total, 1)

    def __str__(self) -> str:
        g = ", ".join(f"{k} {v:,}" for k, v in self.by_group.items())
        return f"trainable {self.trainable:,} / {self.total:,} ({100 * self.fraction:.2f}%) [{g}]"


def _match(name: str, patterns: Iterable[str]) -> bool:
    return any(re.search(p, name) for p in patterns)


def block_index(name: str, patterns: Iterable[str] = BLOCK_PATTERNS) -> int | None:
    """Transformer/stage block index embedded in a parameter name, or None (e.g. patch embed, final norm)."""
    for p in patterns:
        m = re.search(p, name)
        if m:
            return int(m.group(1))
    return None


def is_norm_module(mod: nn.Module, name_re: str = NORM_NAME_RE) -> bool:
    return isinstance(mod, NORM_TYPES) or (bool(name_re) and re.search(name_re, type(mod).__name__) is not None
                                           and any(True for _ in mod.parameters(recurse=False)))


def _norm_param_names(model: nn.Module, name_re: str = NORM_NAME_RE) -> set[str]:
    out = set()
    for mod_name, mod in model.named_modules():
        if is_norm_module(mod, name_re):
            for p_name, _ in mod.named_parameters(recurse=False):
                out.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return out


def classify(model: nn.Module, cfg: EncoderFTConfig) -> dict[str, str]:
    """name -> 'encoder' | 'head' | 'norm' | 'frozen' (pure function; `wrap` applies it)."""
    norm_names = _norm_param_names(model, cfg.norm_name_re)
    enc_names = [n for n, _ in model.named_parameters() if _match(n, cfg.encoder_patterns)]
    keep_blocks: set[int] | None = None
    if cfg.last_n_blocks is not None:
        idx = sorted({b for b in (block_index(n, cfg.block_patterns) for n in enc_names) if b is not None})
        keep_blocks = set(idx[-cfg.last_n_blocks:]) if cfg.last_n_blocks > 0 else set()
    out = {}
    for n, _ in model.named_parameters():
        if _match(n, cfg.freeze_patterns):
            out[n] = "frozen"
        elif _match(n, cfg.head_patterns):
            out[n] = "head"
        elif _match(n, cfg.encoder_patterns):
            in_enc = keep_blocks is None or block_index(n, cfg.block_patterns) in keep_blocks or _match(n, cfg.always_train_patterns)
            if in_enc:
                out[n] = "norm" if n in norm_names else "encoder"
            else:
                out[n] = "norm" if (cfg.train_norm and n in norm_names) else "frozen"
        else:
            out[n] = "frozen"
    return out


def _bn_eval_hook(module: nn.Module, _inputs):
    module.eval()


def wrap(model: nn.Module, cfg: EncoderFTConfig = EncoderFTConfig()) -> nn.Module:
    """Apply `cfg` IN PLACE (requires_grad + frozen-BN hooks) and return the same module. Raises if nothing trains."""
    groups = classify(model, cfg)
    params = dict(model.named_parameters())
    for n, g in groups.items():
        params[n].requires_grad_(g != "frozen")
    if cfg.freeze_bn_stats:
        for mod in model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                frozen = all(not p.requires_grad for p in mod.parameters(recurse=False))
                if frozen and not getattr(mod, "_encoder_ft_hooked", False):
                    mod.register_forward_pre_hook(_bn_eval_hook)
                    mod._encoder_ft_hooked = True
    model._encoder_ft_groups = groups  # consumed by report()/param_groups()
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("encoder_ft.wrap: no trainable parameters — check encoder_patterns/head_patterns against named_parameters()")
    return model


def report(model: nn.Module) -> TrainableReport:
    groups = getattr(model, "_encoder_ft_groups", None)
    by = {"encoder": 0, "head": 0, "norm": 0, "frozen": 0}
    names, trainable, total = [], 0, 0
    for n, p in model.named_parameters():
        total += p.numel()
        g = groups.get(n, "frozen") if groups is not None else ("frozen" if not p.requires_grad else "encoder")
        by[g] += p.numel()
        if p.requires_grad:
            trainable += p.numel(); names.append(n)
    return TrainableReport(trainable, total, by, names)


def param_groups(model: nn.Module, cfg: EncoderFTConfig = EncoderFTConfig()) -> list[dict]:
    """AdamW param groups: encoder (encoder_lr) and head (head_lr); norm/bias without weight decay if configured."""
    groups = getattr(model, "_encoder_ft_groups", None) or classify(model, cfg)
    out: dict[tuple, dict] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = groups.get(n, "frozen")
        lr = cfg.head_lr if g == "head" else cfg.encoder_lr
        wd = 0.0 if (cfg.no_decay_norm_bias and (g == "norm" or n.endswith(".bias") or p.ndim <= 1)) else cfg.weight_decay
        key = ("head" if g == "head" else "encoder", wd)
        out.setdefault(key, {"params": [], "lr": lr, "weight_decay": wd, "name": f"{key[0]}_wd{wd:g}"})["params"].append(p)
    return list(out.values())


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
