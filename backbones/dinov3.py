"""Backbone arm: DINOv3 ViT-B/16 (`dinov3_vitb16`, LVD-1689M weights).

DINOv3 has no ViT-B/14, so the arm is ViT-B/16. Weights are under the DINOv3 License
(not Apache-2.0) and are NOT redistributed by this repo. The user requests access on Hugging Face and exports a
Read token as HF_TOKEN; `scripts/fetch_dinov3.py` downloads facebook/dinov3-vitb16-pretrain-lvd1689m into
../../weights/dinov3/. The token is read from the environment only. Fallback if the weights become unavailable:
DINOv2 ViT-L/14 (`FALLBACK`), flagged in the tables.

Two loaders, same numbers (verified by scripts/verify_dinov3.py: max |diff| of normalized patch tokens ~1e-5):
    build_hf()        transformers `DINOv3ViTModel` straight from the HF safetensors (simple; used for training)
    build_official()  Meta's `dinov3.models.vision_transformer.DinoVisionTransformer` from the pinned hub commit,
                      loaded with the HF weights converted by `convert_hf_to_official()` (reference implementation)
Both return 768-d tokens: [CLS, 4 register/storage tokens, H/16 * W/16 patch tokens]. Inputs: ImageNet mean/std,
H and W multiples of 16 (Carinthia images are cropped to 476x480 by data/preprocess.py, so resize or pad to a
multiple of 16 before the backbone - 480x480 in our default pipeline).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semfm_paths import WEIGHTS  # noqa: E402

DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
HUB_MODEL = "dinov3_vitb16"
HF_REPO = "facebook/dinov3-vitb16-pretrain-lvd1689m"
HF_DIR = WEIGHTS / "dinov3" / "dinov3-vitb16-pretrain-lvd1689m"
HUB_CODE_DIR = WEIGHTS / "torch_hub" / "hub" / f"facebookresearch_dinov3_{DINOV3_COMMIT}"
FALLBACK = "dinov2_vitl14"  # DINOv2 ViT-L/14, only if DINOv3 weights cannot be obtained; mark in tables
PATCH = 16
EMBED_DIM = 768
N_REGISTERS = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def hf_token() -> str:
    """Return the Hugging Face Read token from the environment (HF_TOKEN). Never log or persist its value."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise EnvironmentError(
            "HF_TOKEN is not set. Request DINOv3 access on Hugging Face, then export HF_TOKEN=<read token> "
            "(environment variable only; do not write it into files).")
    return tok


def _require_weights(d: Path = HF_DIR) -> Path:
    if not (d / "model.safetensors").is_file():
        raise FileNotFoundError(f"DINOv3 weights not found in {d}; run scripts/fetch_dinov3.py (needs HF_TOKEN)")
    return d


# --------------------------------------------------------------------------- loaders
def build_hf(device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32):
    """transformers DINOv3ViTModel from the local HF snapshot (no network)."""
    from transformers import AutoModel

    m = AutoModel.from_pretrained(str(_require_weights()), torch_dtype=dtype, local_files_only=True)
    return m.to(device).eval()


def load_hf_state_dict() -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(_require_weights() / "model.safetensors"))


def convert_hf_to_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map transformers DINOv3ViTModel keys onto Meta's DinoVisionTransformer keys (ViT-B/16, 4 registers).

    HF stores q/k/v as separate projections (k without bias, `key_bias=false`); Meta uses one fused qkv Linear with a
    `bias_mask` buffer that zeroes the k bias -> concatenate [q; k; v] and insert zeros for the k bias.
    """
    out: dict[str, torch.Tensor] = {
        "cls_token": sd["embeddings.cls_token"],
        "storage_tokens": sd["embeddings.register_tokens"],
        "mask_token": sd["embeddings.mask_token"].reshape(1, EMBED_DIM),
        "patch_embed.proj.weight": sd["embeddings.patch_embeddings.weight"],
        "patch_embed.proj.bias": sd["embeddings.patch_embeddings.bias"],
        "norm.weight": sd["norm.weight"],
        "norm.bias": sd["norm.bias"],
    }
    n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layer."))
    for i in range(n_layers):
        h, o = f"layer.{i}.", f"blocks.{i}."
        q_w, k_w, v_w = (sd[h + f"attention.{n}_proj.weight"] for n in ("q", "k", "v"))
        q_b = sd[h + "attention.q_proj.bias"]
        k_b = sd.get(h + "attention.k_proj.bias", torch.zeros_like(q_b))
        v_b = sd[h + "attention.v_proj.bias"]
        out[o + "attn.qkv.weight"] = torch.cat([q_w, k_w, v_w], 0)
        out[o + "attn.qkv.bias"] = torch.cat([q_b, k_b, v_b], 0)
        out[o + "attn.proj.weight"] = sd[h + "attention.o_proj.weight"]
        out[o + "attn.proj.bias"] = sd[h + "attention.o_proj.bias"]
        out[o + "ls1.gamma"] = sd[h + "layer_scale1.lambda1"]
        out[o + "ls2.gamma"] = sd[h + "layer_scale2.lambda1"]
        out[o + "mlp.fc1.weight"] = sd[h + "mlp.up_proj.weight"]
        out[o + "mlp.fc1.bias"] = sd[h + "mlp.up_proj.bias"]
        out[o + "mlp.fc2.weight"] = sd[h + "mlp.down_proj.weight"]
        out[o + "mlp.fc2.bias"] = sd[h + "mlp.down_proj.bias"]
        for n in ("norm1", "norm2"):
            out[o + f"{n}.weight"] = sd[h + f"{n}.weight"]
            out[o + f"{n}.bias"] = sd[h + f"{n}.bias"]
    return out


def build_official(device: str | torch.device = "cpu"):
    """Meta's reference DinoVisionTransformer (pinned commit, code cached under weights/torch_hub) with HF weights."""
    if not HUB_CODE_DIR.is_dir():
        os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
        torch.hub._get_cache_or_reload(f"facebookresearch/dinov3:{DINOV3_COMMIT}", force_reload=False,
                                       trust_repo=True, calling_fn="load", skip_validation=True)
    if str(HUB_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(HUB_CODE_DIR))
    from dinov3.hub import backbones as B  # hubconf itself needs torchmetrics; the backbone module does not

    m = B.dinov3_vitb16(pretrained=False)
    missing, unexpected = m.load_state_dict(convert_hf_to_official(load_hf_state_dict()), strict=False)
    allowed_missing = {k for k in missing if k.endswith("bias_mask") or k.startswith("rope_embed.")}  # buffers
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"weight conversion mismatch: missing={sorted(set(missing) - allowed_missing)} "
                           f"unexpected={sorted(unexpected)}")
    return m.to(device).eval()


# --------------------------------------------------------------------------- feature extraction
def preprocess(img_u8: torch.Tensor | "np.ndarray", size: int | tuple[int, int] = 480) -> torch.Tensor:  # noqa: F821
    """uint8 grayscale (H, W) -> float (1, 3, h, w) ImageNet-normalized, resized so h, w are multiples of 16."""
    import numpy as np
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(img_u8)).float() / 255.0
    if x.ndim == 2:
        x = x[None, None].expand(1, 3, -1, -1)
    hw = (size, size) if isinstance(size, int) else size
    if tuple(x.shape[-2:]) != hw:
        x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def patch_tokens_hf(model, x: torch.Tensor) -> torch.Tensor:
    """(B, N_patch, 768) final-norm patch tokens from the transformers model (drops CLS + registers)."""
    out = model(pixel_values=x.to(next(model.parameters()).device))
    return out.last_hidden_state[:, 1 + N_REGISTERS:, :]


@torch.no_grad()
def patch_tokens_official(model, x: torch.Tensor) -> torch.Tensor:
    return model.forward_features(x.to(next(model.parameters()).device))["x_norm_patchtokens"]
