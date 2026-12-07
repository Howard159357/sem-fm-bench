"""backbones/sam2.py — SAM2.1 Hiera-L arm: zero-shot, encoder fine-tune, LoRA, ablations.

    model, groups, note = build_from_cfg(cfg)       # hydra cfg: backbone=sam2_hiera_l adapt={zero_shot,encoder_ft,lora}
    logits = model(x)                               # (B, 1, H, W) logits at the input size, like every other arm
    logits = model(x, mask=y)                       # only for the ORACLE prompt ablation (needs the truth mask)

How the arm works (same input contract as the ViT arms: ImageNet-normalised 3-channel tensor, reflect-padded):
  1. the padded image is resized to SAM's frame (`image_size`, 1024 for Hiera-L) with bilinear interpolation;
  2. prompts never use ground truth in the main table. MAIN = "none": SAM's empty prompt (one padding point, label -1),
     chosen after zero-shot showed none 0.44-0.50 IoU vs 0.14-0.16 for 5 bright-point prompts
     (Carinthia defects are dark; point prompts fail on the dominant class 3). Ablations: "bright"/"dark" = the
     `n_points` brightest/darkest local maxima of the smoothed image (non-maximum suppression radius `nms_px`) as
     positive clicks; "oracle" = `n_points` points spread over the eroded truth mask = supplementary upper bound (uses
     labels at test time; the empty-mask clean class 6 falls back to "none");
  3. image encoder (Hiera trunk + FPN neck) -> prompt encoder -> mask decoder, single mask output, called directly
     (no memory bank, no object-score gating: this is image segmentation, not video tracking);
  4. the 1/4-resolution mask logits are resized back to the padded input size; loss/metrics then use the valid area
     exactly as for the other arms.
Adapters (which parameters train):
  * zero_shot    nothing (epochs 0; train.py skips training and writes select_rule=none);
  * encoder_ft   adapt/encoder_ft.py (the interface SAM2-CD reuses): image encoder trainable (AdamW `lr`=1e-5),
                 prompt encoder + mask decoder frozen. Ablation flags: `last_n_blocks` (only the last N Hiera blocks +
                 neck/pos_embed), `encoder_frozen` (encoder frozen -> decoder-only), `train_prompt_encoder`,
                 `train_decoder` (`head_lr`=1e-4 for those); norm affines inside frozen encoder parts stay trainable
                 (encoder_ft default). Two AdamW groups come from encoder_ft.param_groups;
  * lora         peft LoRA on every trunk `blocks.N.attn.{qkv,proj}` (adapt/lora.add_lora, same targets as the ViT arms),
                 everything else frozen (`train_decoder` optionally unfreezes the mask decoder).
Memory (RTX 4090, Hiera-L @ 1024): `grad_checkpoint` recomputes each trunk block in the backward pass (SAM2-CD measured
~5.4 GB peak with batch 2 x grad_accum 4, ~1.0 s/step); the backbone config sets batch_size 2 / grad_accum 4 so the
effective batch (8) matches the ViT arms. The SAM2 checkpoint is shared with SAM2-CD (sha256 below, never re-downloaded).
Hydra: sam2's own `build_sam2` composes its config through GlobalHydra, which train.py already owns, so the model
is instantiated here from the packaged yaml with OmegaConf + hydra.utils.instantiate (same objects, no compose).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from semfm_paths import WEIGHTS  # noqa: E402

# Pinned source: pip git install @ 2b90b9f5ceec907a1c18123530e92e794ad901a4 (requirements-git.txt)
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
# Checkpoint: $SEMI_AI_WEIGHTS/sam2/sam2.1_hiera_large.pt
#   898,083,611 bytes, sha256 2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
#   source https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt (Meta, Apache-2.0); SOURCE.md / SHA256SUMS alongside.
# encoder_ft groups verified by SAM2-CD on the real model (224,446,642 params): trunk blocks match `.blocks.N.`; parameters
# without a block index = trunk.pos_embed, trunk.pos_embed_window, trunk.patch_embed.proj.*, neck.convs.{0..3}.conv.*;
# full encoder: encoder 212,595,856 + norm 107,424 trainable, 11,743,362 frozen; last_n_blocks=4 + always_train: 62,986,768 + 107,424.
SAM2_CKPT_SHA256 = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
SAM2_CKPT = WEIGHTS / "sam2" / "sam2.1_hiera_large.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"          # inside the sam2 package
SAM2_CFG_TINY = "configs/sam2.1/sam2.1_hiera_t.yaml"     # CPU tests only (random init)
PROMPTS = ("bright", "dark", "none", "oracle")
LORA_TARGETS_HIERA = r".*\.attn\.(qkv|proj)"             # sam2.modeling.backbones.hieradet.MultiScaleAttention
ENCODER_PATTERNS = (r"^sam\.image_encoder\.",)
ALWAYS_TRAIN_PATTERNS = (r"^sam\.image_encoder\.neck\.", r"^sam\.image_encoder\.trunk\.pos_embed")
PROMPT_ENCODER_PATTERN = r"^sam\.sam_prompt_encoder\."
DECODER_PATTERN = r"^sam\.sam_mask_decoder\."


def load_sam2(pretrained: bool = True, cfg_name: str = SAM2_CFG, image_size: int = 1024, ckpt: Path | str | None = None) -> nn.Module:
    """SAM2Base from the packaged yaml (+ the shared checkpoint when `pretrained`). `image_size` != 1024 is for tests."""
    import sam2  # noqa: F401  (initialises GlobalHydra only if nothing else did; we do not compose through it)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(sam2.__file__).parent / cfg_name)
    cfg.model.image_size = int(image_size)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    if pretrained:
        path = Path(ckpt or SAM2_CKPT)
        if not path.is_file():
            raise FileNotFoundError(f"SAM2 checkpoint missing: {path}. Download sam2.1_hiera_large.pt (URL and sha256 in backbones/sam2.py) "
                                    "into $SEMI_AI_WEIGHTS/sam2/.")
        sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
        missing, unexpected = model.load_state_dict(sd)
        if missing or unexpected:
            raise RuntimeError(f"SAM2 checkpoint mismatch: missing {missing[:3]} unexpected {unexpected[:3]}")
    return model.eval()


def _smooth(img: torch.Tensor, k: int = 9) -> torch.Tensor:
    """Two box blurs (~Gaussian) on (B, 1, H, W); replicate padding so the border is not favoured."""
    for _ in range(2):
        img = F.avg_pool2d(F.pad(img, (k // 2,) * 4, mode="replicate"), k, stride=1)
    return img


@torch.no_grad()
def extreme_points(img: torch.Tensor, n: int, polarity: str = "bright", nms_px: int = 15, k: int = 9) -> torch.Tensor:
    """`n` (x, y) pixel coordinates of the brightest (or darkest) local maxima of the smoothed (B, 1, H, W) image.
    Deterministic (no RNG): candidates are local maxima within a (2*nms_px+1) window, ranked by value."""
    s = _smooth(img.float(), k)
    if polarity == "dark":
        s = -s
    peak = s == F.max_pool2d(s, 2 * nms_px + 1, stride=1, padding=nms_px)
    m = min(nms_px, (img.shape[-2] - 1) // 2, (img.shape[-1] - 1) // 2)              # border pixels trivially win the
    peak[..., :m, :] = False; peak[..., -m:, :] = False                                # truncated window test and the
    peak[..., :, :m] = False; peak[..., :, -m:] = False                                # reflect-padded strip lives there
    score = torch.where(peak, s, torch.full_like(s, float("-inf"))).flatten(1)        # (B, H*W)
    n = min(n, score.shape[1])
    idx = score.topk(n, dim=1).indices                                                 # (B, n)
    w = img.shape[-1]
    return torch.stack([(idx % w).float(), (idx // w).float()], dim=-1)               # (B, n, 2) as (x, y)


@torch.no_grad()
def oracle_points(mask: torch.Tensor, n: int, erode_px: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """`n` points spread evenly over the eroded truth mask (B, 1, H, W) -> coords (B, n, 2), labels (B, n) with -1
    (padding = no prompt) for images whose mask is empty. Deterministic. SUPPLEMENTARY ONLY: uses labels."""
    m = mask.float()
    if erode_px > 0:
        m = 1 - F.max_pool2d(1 - m, 2 * erode_px + 1, stride=1, padding=erode_px)   # min-pool = erosion
        m = torch.where(m.flatten(1).any(1)[:, None, None, None], m, mask.float())  # erosion emptied it -> original
    B, _, H, W = m.shape
    coords = torch.zeros(B, n, 2, device=mask.device)
    labels = -torch.ones(B, n, dtype=torch.int32, device=mask.device)
    for b in range(B):
        pos = torch.nonzero(m[b, 0] > 0.5)                                            # (P, 2) as (y, x)
        if len(pos) == 0:
            continue
        pick = torch.linspace(0, len(pos) - 1, n, device=mask.device).round().long()
        coords[b] = pos[pick].flip(-1).float()
        labels[b] = 1
    return coords, labels


class SAM2Segmentor(nn.Module):
    """SAM2 as a plain image segmentor: x (B, 3, H, W) normalised -> logits (B, 1, H, W). See the module docstring."""

    def __init__(self, sam: nn.Module, prompt: str = "bright", n_points: int = 5, image_size: int = 1024,
                 nms_px: int = 15, grad_checkpoint: bool = False):
        super().__init__()
        if prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {PROMPTS}, got {prompt!r}")
        self.sam, self.prompt, self.n_points, self.image_size, self.nms_px = sam, prompt, int(n_points), int(image_size), int(nms_px)
        self.needs_mask = prompt == "oracle"
        self.grad_checkpoint = bool(grad_checkpoint)
        if self.grad_checkpoint:
            enable_block_checkpointing(sam)

    def prompts(self, x: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x.shape
        if self.prompt == "none" or (self.prompt == "oracle" and mask is None):
            return torch.zeros(B, 1, 2, device=x.device), -torch.ones(B, 1, dtype=torch.int32, device=x.device)
        if self.prompt == "oracle":
            coords, labels = oracle_points(mask, self.n_points)
        else:
            coords = extreme_points(x[:, :1], self.n_points, self.prompt, self.nms_px)   # channel 0 = intensity (affine-normalised)
            labels = torch.ones(coords.shape[:2], dtype=torch.int32, device=x.device)
        scale = torch.tensor([self.image_size / W, self.image_size / H], device=x.device)
        return coords * scale, labels

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, _, H, W = x.shape
        S = self.image_size
        coords, labels = self.prompts(x, mask)
        xs = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        sam = self.sam
        backbone_out = sam.forward_image(xs)
        _, feats, _, sizes = sam._prepare_backbone_features(backbone_out)
        if sam.directly_add_no_mem_embed:                       # single image = "no memory" (SAM2 image predictor path)
            feats[-1] = feats[-1] + sam.no_mem_embed
        maps = [f.permute(1, 2, 0).reshape(B, -1, *s) for f, s in zip(feats, sizes)]
        image_embed, high_res = maps[-1], maps[:-1]
        sparse, dense = sam.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        low_res, _, _, _ = sam.sam_mask_decoder(
            image_embeddings=image_embed, image_pe=sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
            repeat_image=False, high_res_features=high_res if sam.use_high_res_features_in_sam else None)
        return F.interpolate(low_res[:, :1].float(), size=(H, W), mode="bilinear", align_corners=False)


def enable_block_checkpointing(sam: nn.Module) -> int:
    """Recompute each Hiera trunk block in the backward pass (same gradients, less activation memory). Idempotent."""
    from torch.utils.checkpoint import checkpoint

    blocks = sam.image_encoder.trunk.blocks
    for blk in blocks:
        if getattr(blk, "_ckpt_wrapped", False):
            continue
        f = blk.forward
        blk.forward = (lambda f: (lambda x: checkpoint(f, x, use_reentrant=False) if torch.is_grad_enabled() else f(x)))(f)
        blk._ckpt_wrapped = True
    return len(blocks)


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def build_segmentor(adapt: str, pretrained: bool = True, prompt: str = "bright", n_points: int = 5, image_size: int = 1024,
                    nms_px: int = 15, grad_checkpoint: bool = False, cfg_name: str = SAM2_CFG, ckpt=None,
                    last_n_blocks: int | None = None, encoder_frozen: bool = False, train_prompt_encoder: bool = False,
                    train_decoder: bool = False, encoder_lr: float = 1e-5, head_lr: float = 1e-4, weight_decay: float = 1e-4,
                    rank: int = 8, alpha: int | None = None, dropout: float = 0.0, lora_lr: float = 1e-4):
    """-> (model, AdamW param groups or None (caller uses adapt.lr), report dict). `adapt` in zero_shot|encoder_ft|lora."""
    model = SAM2Segmentor(load_sam2(pretrained, cfg_name, image_size, ckpt), prompt, n_points, image_size, nms_px, grad_checkpoint)
    for p in model.parameters():
        p.requires_grad_(False)
    if adapt == "zero_shot":
        return model, None, {"trainable": 0}
    if adapt == "encoder_ft":
        from adapt import encoder_ft as eft

        head = tuple(p for flag, p in ((train_prompt_encoder, PROMPT_ENCODER_PATTERN), (train_decoder, DECODER_PATTERN)) if flag)
        fcfg = eft.EncoderFTConfig(encoder_patterns=() if encoder_frozen else ENCODER_PATTERNS, head_patterns=head,
                                   always_train_patterns=ALWAYS_TRAIN_PATTERNS, last_n_blocks=last_n_blocks,
                                   train_norm=not encoder_frozen, encoder_lr=encoder_lr, head_lr=head_lr, weight_decay=weight_decay)
        eft.wrap(model, fcfg)
        rep = eft.report(model)
        return model, eft.param_groups(model, fcfg), {"trainable": rep.trainable, **rep.by_group}
    if adapt == "lora":
        from adapt.lora import add_lora

        add_lora(model.sam.image_encoder.trunk, rank, alpha, dropout, target_modules=LORA_TARGETS_HIERA)
        if train_decoder:
            for n, p in model.named_parameters():
                if n.startswith("sam.sam_mask_decoder."):
                    p.requires_grad_(True)
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lora_lr, "weight_decay": weight_decay}]
        return model, groups, {"trainable": count_trainable(model)}
    raise ValueError(f"adapt={adapt!r} is not a SAM2 arm (zero_shot | encoder_ft | lora)")


def variant_of(adapt: str, prompt: str = "none", last_n_blocks=None, encoder_frozen=False, train_prompt_encoder=False,
               train_decoder=False) -> str:
    """Short tag for the CSV `variant` column / run name: '' for the main setting of each arm (prompt none)."""
    parts = []
    if prompt != "none":
        parts.append(f"p-{prompt}")
    if adapt == "encoder_ft":
        if encoder_frozen:
            parts.append("enc-frozen")
        elif last_n_blocks is not None:
            parts.append(f"last{int(last_n_blocks)}")
        if train_prompt_encoder:
            parts.append("pe")
    if train_decoder:
        parts.append("dec")
    return "+".join(parts)


def build_from_cfg(cfg):
    """Hydra entry used by train.build_model: reads cfg.backbone.* (prompt, n_points, image_size, grad_checkpoint, cfg)
    and cfg.adapt.* (name, lr, head_lr, weight_decay, last_n_blocks, encoder_frozen, train_prompt_encoder,
    train_decoder, rank, alpha, dropout). -> (model, param_groups|None, note string for the CSV params column)."""
    b, a = cfg.backbone, cfg.adapt
    kw = dict(prompt=str(b.get("prompt", "bright")), n_points=int(b.get("n_points", 5)), image_size=int(b.get("image_size", 1024)),
              nms_px=int(b.get("nms_px", 15)), grad_checkpoint=bool(b.get("grad_checkpoint", False)),
              cfg_name=str(b.get("cfg", SAM2_CFG)), pretrained=bool(cfg.pretrained))
    name = str(a.name)
    if name == "encoder_ft":
        kw.update(last_n_blocks=None if a.get("last_n_blocks") is None else int(a.last_n_blocks),
                  encoder_frozen=bool(a.get("encoder_frozen", False)), train_prompt_encoder=bool(a.get("train_prompt_encoder", False)),
                  train_decoder=bool(a.get("train_decoder", False)), encoder_lr=float(a.lr), head_lr=float(a.get("head_lr", 1e-4)),
                  weight_decay=float(a.weight_decay))
    elif name == "lora":
        kw.update(rank=int(a.rank), alpha=None if a.get("alpha") is None else int(a.alpha), dropout=float(a.get("dropout", 0.0)),
                  train_decoder=bool(a.get("train_decoder", False)), lora_lr=float(a.lr), weight_decay=float(a.weight_decay))
    model, groups, rep = build_segmentor(name, **kw)
    note = ";".join(f"{k}={v}" for k, v in rep.items() if k != "trainable")
    note = (";" + note if note else "") + f";prompt={kw['prompt']}x{kw['n_points']}"
    return model, groups, note


def variant_from_cfg(cfg) -> str:
    b, a = cfg.backbone, cfg.adapt
    return variant_of(str(a.name), str(b.get("prompt", "bright")), a.get("last_n_blocks"), bool(a.get("encoder_frozen", False)),
                      bool(a.get("train_prompt_encoder", False)), bool(a.get("train_decoder", False)))
