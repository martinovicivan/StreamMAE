# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Adapted from models_vit.py of MAE (https://github.com/facebookresearch/mae),
# licensed under CC BY-NC 4.0 (see docs/THIRD_PARTY_NOTICES.md).
#
# Modified for StreamMAE: only the ViT-S/B encoder builders are kept.
#
# Used by encoder_impl="legacy". vit_small_patch16 has 6 attention heads, while
# the pretrained MAE ViT-S has 12 (weight shapes are the same).

from functools import partial

import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer


def _vit(embed_dim, num_heads):
    return VisionTransformer(
        patch_size=16,
        embed_dim=embed_dim,
        depth=12,
        num_heads=num_heads,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )


def vit_small_patch16():
    return _vit(384, 6)


def vit_base_patch16():
    return _vit(768, 12)
