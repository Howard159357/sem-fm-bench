"""adapt/full_ft.py — full fine-tuning segmentor: CNN / ViT backbone + UPerNet-style decoder, 1-channel logits.

    model = build_segmentor("resnet50")            # timm ImageNet weights, all parameters trainable
    logits = model(x)                               # (B, 1, H, W) at input resolution

Decoder = PPM (pyramid pooling on the deepest map) + FPN top-down fusion of 4 scales -> 3x3 fuse -> 1x1 head,
bilinear upsample to input size (UPerNet, Xiao et al. 2018, simplified). Shared by every "full_ft" arm so the
head is identical across backbones; only `build_backbone()` differs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TIMM_BACKBONES = {  # name -> (timm model name, out_indices giving strides 4/8/16/32)
    "resnet50": ("resnet50.a1_in1k", (1, 2, 3, 4)),
    "imagenet_vitb16": ("vit_base_patch16_224.augreg_in21k_ft_in1k", None),  # handled separately (single scale)
}


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PPM(nn.Module):
    def __init__(self, cin: int, ch: int, bins=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(b), ConvBNReLU(cin, ch, 1)) for b in bins])
        self.bottleneck = ConvBNReLU(cin + ch * len(bins), ch, 3)

    def forward(self, x):
        outs = [x] + [F.interpolate(s(x), size=x.shape[-2:], mode="bilinear", align_corners=False) for s in self.stages]
        return self.bottleneck(torch.cat(outs, 1))


class UPerHead(nn.Module):
    def __init__(self, in_channels: list[int], ch: int = 256, num_classes: int = 1, dropout: float = 0.1):
        super().__init__()
        self.ppm = PPM(in_channels[-1], ch)
        self.lateral = nn.ModuleList([ConvBNReLU(c, ch, 1) for c in in_channels[:-1]])
        self.fpn = nn.ModuleList([ConvBNReLU(ch, ch, 3) for _ in in_channels[:-1]])
        self.fuse = ConvBNReLU(ch * len(in_channels), ch, 3)
        self.cls = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(ch, num_classes, 1))

    def forward(self, feats: list[torch.Tensor]):
        lat = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.ppm(feats[-1])]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [self.fpn[i](lat[i]) for i in range(len(lat) - 1)] + [lat[-1]]
        outs = [F.interpolate(o, size=outs[0].shape[-2:], mode="bilinear", align_corners=False) for o in outs]
        return self.cls(self.fuse(torch.cat(outs, 1)))


class Segmentor(nn.Module):
    def __init__(self, backbone: nn.Module, in_channels: list[int], ch: int = 256):
        super().__init__()
        self.backbone, self.head = backbone, UPerHead(in_channels, ch)

    def forward(self, x):
        feats = self.backbone(x)
        return F.interpolate(self.head(feats), size=x.shape[-2:], mode="bilinear", align_corners=False)


class ViTPyramid(nn.Module):
    """Plain ViT -> 4-scale pyramid for UPerNet (the simple feature pyramid of BEiT / MAE segmentation): outputs of
    blocks `indices` (stride 16) are mapped to strides 4 / 8 / 16 / 32 by 2x deconv twice / deconv once / identity /
    2x max-pool. Works for any input that is a multiple of the patch size (timm dynamic_img_size)."""

    def __init__(self, vit: nn.Module, indices=(3, 5, 7, 11)):
        super().__init__()
        self.vit, self.indices = vit, list(indices)
        d = int(vit.embed_dim)
        self.up4 = nn.Sequential(nn.ConvTranspose2d(d, d, 2, 2), nn.BatchNorm2d(d), nn.GELU(), nn.ConvTranspose2d(d, d, 2, 2))
        self.up8 = nn.ConvTranspose2d(d, d, 2, 2)
        self.down32 = nn.MaxPool2d(2)
        self.channels = [d] * 4

    def forward(self, x):
        f = self.vit.forward_intermediates(x, indices=self.indices, output_fmt="NCHW", intermediates_only=True)
        return [self.up4(f[0]), self.up8(f[1]), f[2], self.down32(f[3])]


VIT_FULL_FT = ("imagenet_vitb16", "mae_carinthia")   # ViT arms with full fine-tuning + UPerNet


def layer_decay_groups(model: nn.Module, lr: float, weight_decay: float, decay: float) -> list[dict]:
    """Layer-wise learning-rate decay for a Segmentor(ViTPyramid) (BEiT / MAE fine-tuning recipe):
    layer id 0 = patch embedding, cls token, pos-embed; block i -> i + 1; everything else (pyramid deconvs, UPerNet head,
    final norm) -> L + 1, with lr x decay ** (L + 1 - id). L = number of ViT blocks. Weight decay is applied as in the
    flat recipe (same value for every group) so that the only difference to the flat runs is the lr profile."""
    vit = model.backbone.vit
    L = len(vit.blocks)

    def layer_id(n: str) -> int:
        if n.startswith("backbone.vit."):
            sub = n[len("backbone.vit."):]
            if sub.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token")):
                return 0
            if sub.startswith("blocks."):
                return int(sub.split(".")[1]) + 1
        return L + 1

    groups: dict[int, dict] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        i = layer_id(n)
        g = groups.setdefault(i, {"params": [], "lr": lr * decay ** (L + 1 - i), "weight_decay": weight_decay, "layer_id": i})
        g["params"].append(p)
    return [groups[i] for i in sorted(groups)]


def build_backbone(name: str, pretrained: bool = True, seed: int | None = None) -> tuple[nn.Module, list[int]]:
    import timm

    if name in VIT_FULL_FT:
        from backbones.vit import load_vit

        bb = ViTPyramid(load_vit(name, pretrained, seed))
        return bb, bb.channels
    if name not in TIMM_BACKBONES or TIMM_BACKBONES[name][1] is None:
        raise NotImplementedError(f"backbone {name!r} not wired into full_ft yet")
    timm_name, out_indices = TIMM_BACKBONES[name]
    m = timm.create_model(timm_name, pretrained=pretrained, features_only=True, out_indices=out_indices)
    return m, list(m.feature_info.channels())


def build_segmentor(name: str = "resnet50", pretrained: bool = True, ch: int = 256, seed: int | None = None) -> Segmentor:
    bb, chans = build_backbone(name, pretrained, seed)
    return Segmentor(bb, chans, ch)


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """BCE + soft Dice, both restricted to `valid` pixels (padded columns are ignored)."""
    v = valid.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * v).sum() / v.sum().clamp_min(1)
    p = torch.sigmoid(logits) * v
    t = target * v
    inter = (p * t).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + eps)
    return bce + dice.mean()
