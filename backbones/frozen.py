"""backbones/frozen.py — frozen dense features for the frozen-feature evaluations (openworld.py, anomaly_miic.py).

    model, p = load_frozen("dinov2_vitb14", device)            # eval mode, no gradients
    x = prepare(img_u8, p)                                     # (3, H', W') ImageNet-normalised, reflect-padded to p
    fmap = feature_map(model, torch.stack([x, ...]).to(device)) # (B, C, H'/p, W'/p) float32

Same weights and the same `build_features` wrappers as the linear-head / LoRA arms (backbones/vit.py), so the
"frozen" numbers here describe exactly the representation those arms start from. `mae_carinthia` needs a split seed
(one MAE per split seed); these evaluations use the seed-0 MAE (pre-trained on the A_seed0 TRAIN images).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FROZEN_BACKBONES = ("imagenet_vitb16", "dinov2_vitb14", "dinov3_vitb16", "clip_vitb16", "mae_carinthia")
MAE_SEED = 0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


SAM2_FROZEN = "sam2_hiera_l"          # not in FROZEN_BACKBONES (defaults of openworld.py stay the 5 ViT-B arms); MIIC only
SAM2_FROZEN_SIZE = 1024               # SAM2's native frame; 512 MIIC images are resized (bilinear) to it


class SAM2NeckFeatures(torch.nn.Module):
    """Frozen SAM2 image embedding = what the SAM2 mask decoder sees: the 256-d FPN-neck output at stride 16 of the
    `image_size` frame (64 x 64 at 1024). x (B, 3, H, W) normalised -> resized to `image_size` -> (B, 256, S/16, S/16).
    The decoder's constant `no_mem_embed` is not added (a constant shift leaves Euclidean kNN distances unchanged).
    For a 512 input the effective stride is 8 input pixels, so load_frozen returns p = 8 (no padding, 64 x 8 = 512)."""

    def __init__(self, sam: torch.nn.Module, image_size: int = SAM2_FROZEN_SIZE):
        super().__init__()
        self.sam, self.image_size = sam, int(image_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S = self.image_size
        if x.shape[-2:] != (S, S):
            x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        return self.sam.forward_image(x)["vision_features"]


class ResizedInput(torch.nn.Module):
    """Token-density control (MIIC, 2026-11-13): resize the (B, 3, H, W) input to `size` x `size` (bilinear) before a
    ViT, so a 512 image yields size / patch tokens per side (64 x 64 like SAM2: 1024 for patch 16, 896 for patch 14)."""

    def __init__(self, inner: torch.nn.Module, size: int):
        super().__init__()
        self.inner, self.size = inner, int(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.inner(x)


def load_frozen(name: str, device: torch.device | str = "cpu", pretrained: bool = True, tokens: int | None = None,
                in_side: int = 512):
    """-> (model, p). `tokens` (ViTs only; None = native resolution, the main protocol): resize an `in_side` input to
    tokens x patch so the map has tokens x tokens cells; p is then the input pixels per cell (in_side // tokens)."""
    if name == SAM2_FROZEN:          # input 512 -> 1024 frame -> 64 x 64 tokens: one token per 8 x 8 input pixels
        from backbones.sam2 import load_sam2

        if tokens not in (None, SAM2_FROZEN_SIZE // 16):
            raise ValueError(f"{name} runs at its native {SAM2_FROZEN_SIZE} frame only ({SAM2_FROZEN_SIZE // 16} tokens)")
        m = SAM2NeckFeatures(load_sam2(pretrained), SAM2_FROZEN_SIZE).eval().to(device)
        for prm in m.parameters():
            prm.requires_grad_(False)
        return m, 512 * 16 // SAM2_FROZEN_SIZE
    from backbones.vit import build_features, pad_multiple_for

    seed = MAE_SEED if name == "mae_carinthia" else None
    m = build_features(name, pretrained, seed=seed).eval()
    p = int(pad_multiple_for(name))
    if tokens is not None:
        if in_side % tokens:
            raise ValueError(f"in_side {in_side} is not a multiple of tokens {tokens}")
        m, p = ResizedInput(m, tokens * p), in_side // tokens
    m = m.to(device)
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m, p


def prepare(img_u8: np.ndarray, pad_multiple: int, crop_rows: int = 0) -> torch.Tensor:
    """uint8 (H, W) -> float32 (3, H', W'): optional removal of `crop_rows` rows at top and bottom, ImageNet
    normalisation, reflect padding at the bottom / right to a multiple of the patch size."""
    a = img_u8[crop_rows:img_u8.shape[0] - crop_rows] if crop_rows else img_u8
    x = (a.astype(np.float32) / 255.0)[None].repeat(3, axis=0)
    x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    t = torch.from_numpy(np.ascontiguousarray(x))
    ph, pw = (-t.shape[1]) % pad_multiple, (-t.shape[2]) % pad_multiple
    if ph or pw:
        t = F.pad(t[None], (0, pw, 0, ph), mode="reflect")[0]
    return t


@torch.no_grad()
def feature_map(model, x: torch.Tensor, amp: bool = True) -> torch.Tensor:
    """(B, 3, H, W) -> (B, C, h, w) float32. bf16 autocast on CUDA (same as the training arms), fp32 on CPU."""
    on_cuda = x.is_cuda
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and on_cuda):
        f = model(x)
    return f.float()


def mean_embedding(fmap: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) -> (B, C) L2-normalised mean over patch tokens (SAM2-compatible: no CLS token needed)."""
    return F.normalize(fmap.mean(dim=(2, 3)), dim=1)
