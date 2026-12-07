"""backbones/vit.py — one wrapper for every "patch-feature" backbone used by linear_head / lora.

    enc = build_features("dinov2_vitb14")        # nn.Module, frozen or not is the adapter's business
    f = enc(x)                                   # (B, C, H/p, W/p) dense feature map, C = enc.embed_dim
    enc.patch_size, enc.embed_dim, enc.lora_targets  # 14, 768, regex for peft target_modules

All ViTs come from timm with `dynamic_img_size=True`, so any input whose sides are multiples of the patch size
works (Carinthia-S after the right crop is 476x480 -> pad to 480x480 for p=16, 476x490 for p=14; use
`pad_multiple_for(name)` as the dataset's `pad_multiple`). Prefix tokens (cls / register) are dropped and the
patch tokens are reshaped to a 2-D map. Weights are downloaded by timm into $HF_HUB_CACHE (../../weights/hf_cache),
never into the repo.

Weight sources (what the CSV `backbone` column means):
  imagenet_vitb16  timm vit_base_patch16_224.augreg_in21k_ft_in1k  (ImageNet-21k -> 1k, Steiner et al. 2021)
  dinov2_vitb14    Meta torch.hub facebookresearch/dinov2 @ DINOV2_COMMIT, dinov2_vitb14 (OFFICIAL code + weights).
                   Verified (scripts/verify_dinov2.py): timm's vit_base_patch14_dinov2.lvd142m holds the
                   bit-identical weights, but its positional-embedding interpolation differs from Meta's at non-native
                   sizes (490x476: max |diff| 2.3, min cosine 0.93; 518x518: 0). -> official implementation.
  dinov2_vitb14_timm  the timm variant, kept only for that ablation (not part of the benchmark arms)
  clip_vitb16      timm vit_base_patch16_clip_224.openai           (open_clip is the alternative)
  resnet50         timm resnet50.a1_in1k, last stage (stride 32, C=2048) — only for a ResNet linear probe
"""
from __future__ import annotations

import torch
import torch.nn as nn

VIT_SPECS = {
    "imagenet_vitb16": dict(timm="vit_base_patch16_224.augreg_in21k_ft_in1k", patch=16),
    "dinov2_vitb14": dict(hub="dinov2_vitb14", patch=14),                       # official Meta implementation
    "dinov2_vitb14_timm": dict(timm="vit_base_patch14_dinov2.lvd142m", patch=14),
    # OpenAI CLIP ViT-B/16 image tower; CLIP's own mean/std applied on top of our ImageNet normalisation
    "clip_vitb16": dict(timm="vit_base_patch16_clip_224.openai", patch=16,
                        norm=((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))),
    # DINOv3 ViT-B/16 LVD-1689M: transformers DINOv3ViTModel from ../../weights/dinov3 (DINOv3 License)
    "dinov3_vitb16": dict(hf_dinov3=True, patch=16),
    # In-domain MAE (backbones/mae/pretrain.py): timm vit_base_patch16 shape, local weights (480x480 grid).
    # one MAE per split seed, pre-trained on that seed's TRAIN images only -> the fine-tuning run's `seed` picks it.
    "mae_carinthia": dict(local="mae-carinthia/mae_vitb16_carinthia_s{seed}.pth", patch=16),
}


def load_vit(name: str, pretrained: bool = True, seed: int | None = None) -> nn.Module:
    """timm ViT (no head, dynamic_img_size) for a VIT_SPECS entry with `timm` or `local` weights. Local weight paths
    may contain `{seed}` (per-split-seed MAE); then `seed` (the run's split seed) is required."""
    import timm

    spec = VIT_SPECS[name]
    if "local" in spec:
        from backbones.mae.model import load_encoder
        from semfm_paths import WEIGHTS

        if pretrained:
            if "{seed}" in spec["local"] and seed is None:
                raise ValueError(f"{name}: weights are per split seed ({spec['local']}); pass the run's seed")
            return load_encoder(WEIGHTS / spec["local"].format(seed=seed), img_size=480, dynamic_img_size=True)
        return timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, img_size=480, dynamic_img_size=True)
    return timm.create_model(spec["timm"], pretrained=pretrained, num_classes=0, dynamic_img_size=True)
CNN_SPECS = {"resnet50": dict(timm="resnet50.a1_in1k", stride=32)}
LORA_TARGETS_VIT = r".*\.attn\.(qkv|proj)"   # peft target_modules regex: attention projections of every block


class ViTFeatures(nn.Module):
    """timm ViT -> dense patch-feature map (B, C, H/p, W/p)."""

    def __init__(self, vit: nn.Module, patch_size: int):
        super().__init__()
        self.vit, self.patch_size, self.embed_dim = vit, patch_size, int(vit.embed_dim)
        self.lora_targets = LORA_TARGETS_VIT

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"input {H}x{W} not a multiple of patch size {self.patch_size}; pad with data.preprocess.pad_to_multiple")
        tok = self.vit.forward_features(x)                       # (B, prefix + N, C), already final-normed
        tok = tok[:, self.vit.num_prefix_tokens:]
        h, w = H // self.patch_size, W // self.patch_size
        return tok.transpose(1, 2).reshape(B, self.embed_dim, h, w)


class OfficialDinoV2Features(nn.Module):
    """Meta's DinoVisionTransformer (torch.hub, pinned commit) -> dense patch-feature map (B, C, H/p, W/p).
    Uses forward_features()["x_norm_patchtokens"]; Meta's own pos-embed interpolation handles any multiple of 14."""

    def __init__(self, model: nn.Module, patch_size: int = 14):
        super().__init__()
        self.model, self.patch_size, self.embed_dim = model, patch_size, int(model.embed_dim)
        self.lora_targets = LORA_TARGETS_VIT                        # blocks.N.attn.{qkv,proj} exist in Meta's Attention too

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"input {H}x{W} not a multiple of patch size {self.patch_size}; pad with data.preprocess.pad_to_multiple")
        tok = self.model.forward_features(x)["x_norm_patchtokens"]  # (B, N, C)
        return tok.transpose(1, 2).reshape(B, self.embed_dim, H // self.patch_size, W // self.patch_size)


LORA_TARGETS_HF_DINOV3 = r".*\.attention\.(q_proj|k_proj|v_proj|o_proj)"   # transformers DINOv3ViTLayer attention


class HFDinoV3Features(nn.Module):
    """transformers DINOv3ViTModel (local snapshot, backbones/dinov3.py) -> (B, 768, H/16, W/16) final-norm patch
    tokens (CLS + 4 register tokens dropped). DINOv3 was trained with ImageNet mean/std = our pipeline's normalisation.
    LoRA targets the separate q/k/v/o projections (equivalent to timm's fused qkv + proj; the LoRA parameter count
    differs slightly because q, k, v get one adapter each)."""

    def __init__(self, model: nn.Module, patch_size: int = 16, n_registers: int = 4):
        super().__init__()
        self.model, self.patch_size, self.n_prefix = model, patch_size, 1 + n_registers
        self.embed_dim = int(model.config.hidden_size)
        self.lora_targets = LORA_TARGETS_HF_DINOV3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"input {H}x{W} not a multiple of patch size {self.patch_size}; pad with data.preprocess.pad_to_multiple")
        tok = self.model(pixel_values=x).last_hidden_state[:, self.n_prefix:]
        return tok.transpose(1, 2).reshape(B, self.embed_dim, H // self.patch_size, W // self.patch_size)


def _load_hf_dinov3(pretrained: bool) -> nn.Module:
    if pretrained:
        from backbones.dinov3 import build_hf

        return build_hf("cpu")
    from transformers import AutoConfig, AutoModel

    from backbones.dinov3 import HF_DIR

    return AutoModel.from_config(AutoConfig.from_pretrained(str(HF_DIR)))


class Renormalise(nn.Module):
    """ImageNet-normalised input (our pipeline) -> the backbone's own mean/std (exact affine), then the backbone."""

    def __init__(self, inner: nn.Module, mean, std):
        super().__init__()
        self.inner = inner
        im_m, im_s = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        m, s = torch.tensor(mean), torch.tensor(std)
        self.register_buffer("scale", (im_s / s).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", ((im_m - m) / s).view(1, 3, 1, 1), persistent=False)
        for k in ("patch_size", "embed_dim", "lora_targets"):
            setattr(self, k, getattr(inner, k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x * self.scale + self.shift)


def _load_official_dinov2(hub_name: str, pretrained: bool) -> nn.Module:
    import os

    from backbones.dinov2 import DINOV2_COMMIT
    from semfm_paths import WEIGHTS

    os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch_hub"))
    return torch.hub.load(f"facebookresearch/dinov2:{DINOV2_COMMIT}", hub_name, pretrained=pretrained, skip_validation=True)


class CNNFeatures(nn.Module):
    """timm CNN, deepest stage only (for a linear probe on a CNN)."""

    def __init__(self, cnn: nn.Module, stride: int):
        super().__init__()
        self.cnn, self.patch_size, self.embed_dim = cnn, stride, int(cnn.feature_info.channels()[-1])
        self.lora_targets = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cnn(x)[-1]


def pad_multiple_for(name: str) -> int:
    if name in VIT_SPECS:
        return VIT_SPECS[name]["patch"]
    if name in CNN_SPECS:
        return CNN_SPECS[name]["stride"]
    raise KeyError(name)


def build_features(name: str, pretrained: bool = True, seed: int | None = None) -> nn.Module:
    import timm

    if name in VIT_SPECS:
        spec = VIT_SPECS[name]
        if "hub" in spec:
            return OfficialDinoV2Features(_load_official_dinov2(spec["hub"], pretrained), spec["patch"])
        if spec.get("hf_dinov3"):
            return HFDinoV3Features(_load_hf_dinov3(pretrained), spec["patch"])
        enc = ViTFeatures(load_vit(name, pretrained, seed), spec["patch"])
        return Renormalise(enc, *spec["norm"]) if "norm" in spec else enc
    if name in CNN_SPECS:
        spec = CNN_SPECS[name]
        cnn = timm.create_model(spec["timm"], pretrained=pretrained, features_only=True, out_indices=(4,))
        return CNNFeatures(cnn, spec["stride"])
    raise NotImplementedError(f"backbone {name!r} is not a patch-feature backbone (see backbones/vit.py)")
