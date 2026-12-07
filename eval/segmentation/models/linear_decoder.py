# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: solo-learn encoder options only.

from models.encoder import Encoder
import torch.nn as nn
import torch


class LinearDecoder(Encoder):
    def __init__(
        self,
        num_classes,
        img_size,
        solo_method: str,
        solo_arch: str,
        patch_size: int = 16,
        ckpt_path: str = "",
        ckpt_prefix: str = "backbone",
    ):
        super().__init__(
            img_size=img_size,
            ckpt_path=ckpt_path,
            solo_method=solo_method,
            solo_arch=solo_arch,
            patch_size=patch_size,
            ckpt_prefix=ckpt_prefix,
        )

        self.head = nn.Linear(self.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        x = self.head(x)
        x = x.transpose(1, 2)

        return x.reshape(x.shape[0], -1, *self.grid_size)
