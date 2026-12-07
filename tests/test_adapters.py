"""Adapters: ViT feature maps, linear probe, LoRA injection, k-shot schedule. CPU, random weights, tiny inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from backbones import vit as bv  # noqa: E402


def _tiny_vit(patch: int):
    """A 2-block ViT with the timm names (blocks.N.attn.qkv/proj) so LoRA targets resolve; no download."""
    import timm

    m = timm.create_model("vit_tiny_patch16_224" if patch == 16 else "vit_small_patch14_dinov2", pretrained=False,
                          num_classes=0, dynamic_img_size=True, depth=2)
    return bv.ViTFeatures(m, patch)


def test_vit_features_shape_and_patch_check():
    enc = _tiny_vit(16)
    f = enc(torch.zeros(2, 3, 64, 96))
    assert tuple(f.shape) == (2, enc.embed_dim, 4, 6)
    with pytest.raises(ValueError):
        enc(torch.zeros(1, 3, 60, 64))
    enc14 = _tiny_vit(14)
    assert tuple(enc14(torch.zeros(1, 3, 42, 56)).shape) == (1, enc14.embed_dim, 3, 4)
    assert bv.pad_multiple_for("dinov2_vitb14") == 14 and bv.pad_multiple_for("imagenet_vitb16") == 16 and bv.pad_multiple_for("resnet50") == 32


def test_linear_probe_freezes_encoder_and_trains_head_only():
    from adapt.linear_head import FeatureSegmentor, count_trainable

    enc = _tiny_vit(16)
    m = FeatureSegmentor(enc, enc.embed_dim, freeze_encoder=True)
    assert count_trainable(m) == enc.embed_dim + 1
    m.train()
    assert not m.encoder.training and m.head.training          # frozen encoder stays in eval mode
    y = m(torch.randn(1, 3, 32, 48))
    assert tuple(y.shape) == (1, 1, 32, 48)
    y.sum().backward()
    assert m.head.weight.grad is not None and all(p.grad is None for p in m.encoder.parameters())


def test_lora_injection_trains_only_adapters_and_head():
    from adapt.lora import add_lora, FeatureSegmentor, count_trainable

    enc = add_lora(_tiny_vit(16), rank=4)
    lora_names = [n for n, p in enc.named_parameters() if p.requires_grad]
    assert lora_names and all("lora_" in n for n in lora_names)
    assert any(".attn.qkv." in n for n in lora_names) and any(".attn.proj." in n for n in lora_names)
    assert not any(".mlp." in n for n in lora_names)
    m = FeatureSegmentor(enc, enc.embed_dim, freeze_encoder=False)
    n_head = enc.embed_dim + 1
    assert count_trainable(m) == sum(p.numel() for p in enc.parameters() if p.requires_grad) + n_head
    y = m(torch.randn(1, 3, 32, 32)); y.sum().backward()
    assert all(p.grad is not None for n, p in enc.named_parameters() if "lora_" in n)
    with pytest.raises(ValueError):
        add_lora(_tiny_vit(16), rank=4, target_modules=r"nothing_matches")


def test_kshot_schedule():
    from train import schedule

    assert schedule(3211, 8, 20, 400, 20) == (8, 401, 20, 401)          # full: epochs win, eval every epoch
    bs, spe, ep, every = schedule(8, 8, 20, 400, 20)                     # 1-shot x 5 classes + extras ~ 8 images
    assert (bs, spe, ep) == (8, 1, 400) and every == 20
    bs, spe, ep, every = schedule(5, 8, 20, 400, 20)                     # fewer images than the batch
    assert (bs, spe, ep, every) == (5, 1, 400, 20)
    bs, spe, ep, every = schedule(43, 8, 10, 400, 20)                    # 10-shot: 43 imgs -> 5 steps/epoch -> 80 epochs
    assert (bs, spe, ep) == (8, 5, 80) and every == 20


def test_official_dinov2_wrapper_matches_hub(tmp_path):
    """Official DINOv2 wrapper: same tokens as Meta's forward_features, LoRA targets resolve. Needs cached hub code."""
    import os
    from pathlib import Path

    hub = Path(os.environ.get("TORCH_HOME", str(REPO / "../../weights/torch_hub"))) / "hub"
    if not any(hub.glob("facebookresearch_dinov2_*")):
        pytest.skip("DINOv2 hub code not cached")
    enc = bv.build_features("dinov2_vitb14", pretrained=False).eval()      # random init: no checkpoint download
    x = torch.randn(1, 3, 42, 56)
    with torch.no_grad():
        f = enc(x); ref = enc.model.forward_features(x)["x_norm_patchtokens"]
    assert tuple(f.shape) == (1, 768, 3, 4) and torch.equal(f.flatten(2).transpose(1, 2), ref)
    from adapt.lora import add_lora

    names = [n for n, p in add_lora(enc, rank=2).named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names) and any(".attn.qkv." in n for n in names)


def test_dinov3_wrapper_and_lora_targets():
    """DINOv3 (transformers, local weights) gives (B, 768, H/16, W/16); LoRA hits q/k/v/o projections only."""
    from backbones.dinov3 import HF_DIR

    if not (HF_DIR / "model.safetensors").is_file():
        pytest.skip("DINOv3 weights not available")
    enc = bv.build_features("dinov3_vitb16", pretrained=True).eval()
    with torch.no_grad():
        f = enc(torch.randn(1, 3, 48, 64))
    assert tuple(f.shape) == (1, 768, 3, 4)
    from adapt.lora import add_lora

    names = [n for n, p in add_lora(enc, rank=2).named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ".attention." in n for n in names)
    assert {n.split(".attention.")[1].split(".")[0] for n in names} == {"q_proj", "k_proj", "v_proj", "o_proj"}


def test_clip_renormalisation_is_exact():
    """CLIP sees its own mean/std: ImageNet-normalised input -> raw [0,1] -> CLIP-normalised, applied exactly."""
    m, s = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    seen = {}

    class Probe(torch.nn.Module):
        patch_size, embed_dim, lora_targets = 16, 4, None

        def forward(self, x):
            seen["x"] = x
            return x

    raw = torch.rand(1, 3, 8, 8)
    im = (raw - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    bv.Renormalise(Probe(), m, s)(im)
    want = (raw - torch.tensor(m).view(1, 3, 1, 1)) / torch.tensor(s).view(1, 3, 1, 1)
    assert torch.allclose(seen["x"], want, atol=1e-5)
    enc = bv.build_features("clip_vitb16", pretrained=False)
    assert isinstance(enc, bv.Renormalise) and enc.patch_size == 16 and enc.embed_dim == 768
