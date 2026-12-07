# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in eval/depth/LICENSE (Pixio, FAIR Noncommercial Research License).
# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------
# Modified for StreamMAE: derived from Pixio's common/pixio.py, builds solo-learn ViTs.

import os
import sys
from typing import Optional

import torch
import torch.nn as nn
from timm.layers import resample_abs_pos_embed, resample_abs_pos_embed_nhwc

from . import models_vit_legacy


def _add_solo_repo_to_path() -> None:
    this_dir = os.path.dirname(__file__)
    # eval/depth/common -> repository root (contains solo/)
    candidate_dirs = [
        os.path.abspath(os.path.join(this_dir, "../../..")),
    ]
    for path in candidate_dirs:
        if os.path.isdir(os.path.join(path, "solo")) and path not in sys.path:
            sys.path.insert(0, path)
            return


class MAEViTAdapter(nn.Module):
    """Wraps a timm-style ViT and returns per-block token features for the DPT head."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit
        self.embed_dim = vit.embed_dim
        self.patch_embed = vit.patch_embed
        # Position embeddings are interpolated here, and patch_embed returns tokens (NLC).
        self.patch_embed.flatten = True
        if hasattr(self.patch_embed, "strict_img_size"):
            self.patch_embed.strict_img_size = False

    def _patch_size(self) -> tuple[int, int]:
        patch_size = self.patch_embed.patch_size
        if isinstance(patch_size, int):
            return patch_size, patch_size
        return patch_size[0], patch_size[1]

    def _interpolate_pos_embed(self, image_hw: tuple[int, int]) -> torch.Tensor:
        image_h, image_w = image_hw
        patch_h_size, patch_w_size = self._patch_size()
        grid_size = (image_h // patch_h_size, image_w // patch_w_size)

        pos_embed = self.vit.pos_embed
        if pos_embed.dim() == 4:
            # Resize as in benchmark-vfm-ss, then flatten.
            pos_embed = resample_abs_pos_embed_nhwc(
                pos_embed, [max(grid_size), max(grid_size)]
            )[:, : grid_size[0], : grid_size[1], :]
            pos_embed = pos_embed.reshape(1, grid_size[0] * grid_size[1], -1)
            return pos_embed

        num_prefix_tokens = (
            0
            if getattr(self.vit, "no_embed_class", False)
            else getattr(self.vit, "num_prefix_tokens", 1)
        )
        pos_embed = resample_abs_pos_embed(
            pos_embed,
            [max(grid_size), max(grid_size)],
            num_prefix_tokens=num_prefix_tokens,
        )
        prefix_pos_embed = pos_embed[:, :num_prefix_tokens, :]
        pos_embed = pos_embed[:, num_prefix_tokens:, :]
        pos_embed = pos_embed.reshape(1, max(grid_size), max(grid_size), -1)[
            :, : grid_size[0], : grid_size[1], :
        ]
        pos_embed = torch.cat([prefix_pos_embed, pos_embed.flatten(1, 2)], dim=1)
        return pos_embed

    def forward(self, x: torch.Tensor, block_ids: Optional[list[int]] = None):
        bsz = x.shape[0]
        image_h, image_w = x.shape[-2:]
        patch_h_size, patch_w_size = self._patch_size()
        assert image_h % patch_h_size == 0, f"height {image_h} must be divisible by patch size {patch_h_size}"
        assert image_w % patch_w_size == 0, f"width {image_w} must be divisible by patch size {patch_w_size}"
        grid_h, grid_w = image_h // patch_h_size, image_w // patch_w_size
        if hasattr(self.patch_embed, "img_size"):
            self.patch_embed.img_size = (image_h, image_w)
        if hasattr(self.patch_embed, "grid_size"):
            self.patch_embed.grid_size = (grid_h, grid_w)
        if hasattr(self.patch_embed, "num_patches"):
            self.patch_embed.num_patches = grid_h * grid_w
        x = self.patch_embed(x)

        pos_embed = self._interpolate_pos_embed((image_h, image_w))
        if getattr(self.vit, "no_embed_class", False):
            x = x + pos_embed
        prefix_tokens = []
        if hasattr(self.vit, "cls_token") and self.vit.cls_token is not None:
            prefix_tokens.append(self.vit.cls_token.expand(bsz, -1, -1))
        if hasattr(self.vit, "reg_token") and self.vit.reg_token is not None:
            prefix_tokens.append(self.vit.reg_token.expand(bsz, -1, -1))
        if prefix_tokens:
            prefix_tokens = torch.cat(prefix_tokens, dim=1)
            x = torch.cat((prefix_tokens, x), dim=1)

        if not getattr(self.vit, "no_embed_class", False):
            x = x + pos_embed
        x = self.vit.pos_drop(x)
        x = self.vit.norm_pre(x)

        num_prefix_tokens = getattr(self.vit, "num_prefix_tokens", 1)

        features = []
        if block_ids is None:
            block_ids = list(range(len(self.vit.blocks)))

        for i, blk in enumerate(self.vit.blocks):
            x = blk(x)
            if i in block_ids:
                x_norm = self.vit.norm(x)
                features.append(
                    {
                        'patch_tokens': x[:, num_prefix_tokens:],
                        'cls_tokens': x[:, :num_prefix_tokens],
                        'patch_tokens_norm': x_norm[:, num_prefix_tokens:],
                        'cls_tokens_norm': x_norm[:, :num_prefix_tokens],
                    }
                )
        return features


METHODS = ("mae", "dino", "mocov3")
ARCHS = ("vit_small", "vit_base")


def build_encoder(method: str, arch: str, encoder_impl: str = "solo") -> MAEViTAdapter:
    """ViT/16 encoder for the DPT head.

    encoder_impl="solo" (default): the pretraining backbone, `solo.backbones.vit.<arch>(<method>)`.
    encoder_impl="legacy" (MAE only): `models_vit_legacy.<arch>_patch16`, a timm ViT with 6 heads
    for ViT-S instead of 12. The paper's MAE ViT-S depth numbers were computed with it.
    """
    if method not in METHODS or arch not in ARCHS:
        raise ValueError(f"Unsupported encoder {method}/{arch}, expected {METHODS} x {ARCHS}")
    _add_solo_repo_to_path()  # also needed by misc.load_pretrained_ckp
    if encoder_impl == "legacy":
        if method != "mae":
            raise ValueError("encoder_impl='legacy' only applies to MAE checkpoints")
        return MAEViTAdapter(getattr(models_vit_legacy, f"{arch}_patch16")())
    if encoder_impl != "solo":
        raise ValueError(f"encoder_impl must be 'solo' or 'legacy', got {encoder_impl!r}")
    from solo.backbones import vit as vit_backbones

    return MAEViTAdapter(getattr(vit_backbones, arch)(method, patch_size=16, dynamic_img_size=False))
