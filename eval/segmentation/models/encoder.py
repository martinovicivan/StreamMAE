# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: solo-learn ViT encoders only.

import sys
from pathlib import Path

import torch
import torch.nn as nn
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import resample_abs_pos_embed

# eval/segmentation/models -> repository root (contains solo/)
_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from solo.backbones import vit as vit_backbones  # noqa: E402


def load_backbone_state_dict(ckpt_path: str, ckpt_prefix: str, method: str) -> dict:
    """Encoder weights from a solo-learn ``.ckpt`` (``<prefix>.<key>``) or an encoder
    exported by scripts/export_timm.py (``model.safetensors``), see
    ``solo.backbones.vit.load_encoder_state_dict``. ``head.*`` keys are dropped.
    Raises if the checkpoint was pretrained with another method."""
    state_dict = vit_backbones.load_encoder_state_dict(ckpt_path, method, ckpt_prefix)
    return {k: v for k, v in state_dict.items() if not k.startswith("head.")}


class Encoder(nn.Module):
    def __init__(
        self,
        img_size: tuple[int, int],
        ckpt_path: str,
        solo_method: str,
        solo_arch: str,
        patch_size: int = 16,
        ckpt_prefix: str = "backbone",
    ):
        super().__init__()
        # Written to the results txt file.
        self.ckpt_path, self.ckpt_prefix = ckpt_path, ckpt_prefix
        self.backbone_impl, self.solo_method, self.solo_arch = "solo", solo_method, solo_arch
        self.encoder = getattr(vit_backbones, solo_arch)(
            solo_method, patch_size=patch_size, img_size=img_size, dynamic_img_size=False
        )
        self.embed_dim = self.encoder.embed_dim
        self.grid_size = tuple(round(size / patch_size) for size in img_size)
        if self.grid_size[0] != self.grid_size[1]:
            raise ValueError("img_size must be square")

        # ImageNet mean/std, as in pretraining.
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_DEFAULT_MEAN).reshape(1, -1, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_DEFAULT_STD).reshape(1, -1, 1, 1))

        if not ckpt_path:
            raise ValueError("a pretrained checkpoint is required (model.network.ckpt_path)")
        state_dict = load_backbone_state_dict(ckpt_path, ckpt_prefix, solo_method)
        pos_embed = state_dict.get("pos_embed")
        if pos_embed is not None and pos_embed.shape != self.encoder.pos_embed.shape:
            state_dict["pos_embed"] = resample_abs_pos_embed(
                pos_embed, list(self.grid_size), num_prefix_tokens=self.encoder.num_prefix_tokens
            )
        self.encoder.load_state_dict(state_dict, strict=True)

    def forward(self, x: torch.Tensor):
        x = (x - self.pixel_mean) / self.pixel_std
        x = self.encoder.forward_features(x)
        return x[:, self.encoder.num_prefix_tokens :]
