"""Backbone arm: DINOv2. Built in backbones/vit.py. This file pins the official DINOv2 code commit that vit.py loads.

Weights are cached under $SEMI_AI_WEIGHTS, never inside the repo.
"""
# Pinned source: torch.hub.load("facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8", "dinov2_vitb14", skip_validation=True)
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
