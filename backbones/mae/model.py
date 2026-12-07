"""backbones/mae/model.py — masked autoencoder (He et al., CVPR 2022) with a timm ViT-B/16 encoder.

    mae = MAE(img_size=224)                       # encoder = timm VisionTransformer (vit_base_patch16 shape)
    loss, pred, mask = mae(x)                     # x (B, 3, S, S) ImageNet-normalised grey replicated to 3 channels
    sd = export_encoder(mae, img_size=480)        # timm state_dict for vit_base_patch16 at 480 (30x30 patch grid)

Written from the paper, not copied from Meta's repository (CC BY-NC): encoder blocks / patch embedding come from
timm, the decoder is 8 timm blocks of width 512. Positional embeddings are fixed 2-D sin-cos on UN-normalised patch
indices, so the grid can be extended exactly to any size at export (a 224 crop's 14x14 grid -> the 30x30 grid of a
480x480 fine-tuning input) without interpolation: patch (i, j) gets the same vector whatever the grid size, which
keeps the pixel scale of native-resolution crops consistent with fine-tuning.
Loss: per-patch normalised pixels (norm_pix_loss) on the grey channel, mean over MASKED patches only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

PATCH = 16


def sincos_2d(embed_dim: int, grid_h: int, grid_w: int, cls_token: bool = True) -> torch.Tensor:
    """(1 [+1], grid_h*grid_w, D) fixed 2-D sin-cos embedding on integer patch indices (row-major)."""
    assert embed_dim % 4 == 0
    gh, gw = np.meshgrid(np.arange(grid_h, dtype=np.float64), np.arange(grid_w, dtype=np.float64), indexing="ij")

    def one_d(d: int, pos: np.ndarray) -> np.ndarray:
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = pos.reshape(-1)[:, None] * omega[None]
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb = np.concatenate([one_d(embed_dim // 2, gh), one_d(embed_dim // 2, gw)], axis=1)   # (H*W, D): rows then cols
    if cls_token:
        emb = np.concatenate([np.zeros((1, embed_dim)), emb], axis=0)
    return torch.from_numpy(emb).float()[None]


def make_encoder(img_size: int = 224, **kw) -> nn.Module:
    """timm ViT-B/16 (no head) with fixed sin-cos pos-embed for an img_size x img_size grid."""
    import timm

    enc = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, img_size=img_size, **kw)
    g = img_size // PATCH
    enc.pos_embed = nn.Parameter(sincos_2d(enc.embed_dim, g, g), requires_grad=False)
    return enc


class MAE(nn.Module):
    def __init__(self, img_size: int = 224, mask_ratio: float = 0.75, dec_dim: int = 512, dec_depth: int = 8,
                 dec_heads: int = 16, in_chans_target: int = 1, norm_pix_loss: bool = True):
        super().__init__()
        from timm.models.vision_transformer import Block

        self.img_size, self.mask_ratio, self.norm_pix_loss, self.c_t = img_size, float(mask_ratio), norm_pix_loss, in_chans_target
        self.encoder = make_encoder(img_size)
        D, g = self.encoder.embed_dim, img_size // PATCH
        self.grid = g
        self.dec_embed = nn.Linear(D, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(sincos_2d(dec_dim, g, g), requires_grad=False)
        self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_heads, mlp_ratio=4.0, qkv_bias=True) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, PATCH * PATCH * in_chans_target)
        nn.init.normal_(self.mask_token, std=0.02)
        torch.nn.init.normal_(self.encoder.cls_token, std=0.02)
        w = self.encoder.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        for m in [self.dec_embed, self.dec_pred, *self.dec_blocks.modules(), self.dec_norm]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    # ---- helpers
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, S, S) -> (B, N, p*p*C) using the first `in_chans_target` channels (grey is replicated)."""
        x = x[:, : self.c_t]
        B, C, S, _ = x.shape
        g = S // PATCH
        x = x.reshape(B, C, g, PATCH, g, PATCH).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, g * g, PATCH * PATCH * C)

    def random_masking(self, n_batch: int, n: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keep = int(round(n * (1 - self.mask_ratio)))
        noise = torch.rand(n_batch, n, device=device)
        shuffle = noise.argsort(dim=1)
        restore = shuffle.argsort(dim=1)
        ids_keep = shuffle[:, :keep]
        mask = torch.ones(n_batch, n, device=device)
        mask[:, :keep] = 0
        return ids_keep, torch.gather(mask, 1, restore), restore

    # ---- forward
    def forward_encoder(self, x: torch.Tensor):
        enc = self.encoder
        t = enc.patch_embed(x)                                        # (B, N, D) — timm flattens unless dynamic
        if t.dim() == 4:
            t = t.flatten(1, 2)
        t = t + enc.pos_embed[:, 1:]
        ids_keep, mask, restore = self.random_masking(t.shape[0], t.shape[1], x.device)
        t = torch.gather(t, 1, ids_keep[..., None].expand(-1, -1, t.shape[-1]))
        cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(t.shape[0], -1, -1)
        t = torch.cat([cls, t], 1)
        for blk in enc.blocks:
            t = blk(t)
        return enc.norm(t), mask, restore

    def forward_decoder(self, t: torch.Tensor, restore: torch.Tensor) -> torch.Tensor:
        t = self.dec_embed(t)
        B, n_vis, C = t.shape
        n = restore.shape[1]
        masks = self.mask_token.expand(B, n + 1 - n_vis, -1)
        body = torch.cat([t[:, 1:], masks], 1)
        body = torch.gather(body, 1, restore[..., None].expand(-1, -1, C))
        t = torch.cat([t[:, :1], body], 1) + self.dec_pos
        for blk in self.dec_blocks:
            t = blk(t)
        return self.dec_pred(self.dec_norm(t))[:, 1:]

    def loss(self, x: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        target = self.patchify(x)
        if self.norm_pix_loss:
            mu, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
            target = (target - mu) / (var + 1e-6) ** 0.5
        per_patch = ((pred.float() - target.float()) ** 2).mean(-1)
        return (per_patch * mask).sum() / mask.sum()

    def forward(self, x: torch.Tensor):
        t, mask, restore = self.forward_encoder(x)
        pred = self.forward_decoder(t, restore)
        return self.loss(x, pred, mask), pred, mask


def export_encoder(mae: MAE, img_size: int = 480) -> dict:
    """Encoder state_dict for timm `vit_base_patch16_224` created with img_size=`img_size`: the sin-cos grid is
    regenerated for img_size/16 patches (exact extension, see module docstring); everything else is copied."""
    sd = {k: v.detach().cpu().clone() for k, v in mae.encoder.state_dict().items()}
    g = img_size // PATCH
    sd["pos_embed"] = sincos_2d(mae.encoder.embed_dim, g, g)
    return sd


def load_encoder(path, img_size: int = 480, dynamic_img_size: bool = True) -> nn.Module:
    """timm ViT-B/16 with the exported MAE encoder weights (strict load)."""
    import timm

    sd = torch.load(path, map_location="cpu", weights_only=True)
    enc = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, img_size=img_size,
                            dynamic_img_size=dynamic_img_size)
    enc.load_state_dict(sd, strict=True)
    return enc
