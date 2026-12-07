# Copyright 2023 solo-learn development team.

# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies
# or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#
# Adapted from solo-learn (https://github.com/vturrisi/solo-learn).
# Modified for StreamMAE: ViT projector only, optional SWA copy of the online backbone.

from typing import Any, Dict, List, Sequence, Tuple

import omegaconf
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel

from solo.losses.mocov3 import mocov3_loss_func
from solo.methods.base import BaseMomentumMethod
from solo.utils.misc import omegaconf_select
from solo.utils.momentum import initialize_momentum_params


def _swa_avg_fn(averaged_param, model_param, num_averaged):
    """Running mean for floating point tensors. Integer buffers are copied."""
    if not model_param.is_floating_point():
        return model_param
    return averaged_param + (model_param - averaged_param) / (num_averaged + 1)


class MoCoV3(BaseMomentumMethod):
    def __init__(self, cfg: omegaconf.DictConfig):
        """Implements MoCo V3 (https://arxiv.org/abs/2104.02057).

        Extra cfg settings:
            method_kwargs:
                proj_output_dim (int): number of dimensions of projected features.
                proj_hidden_dim (int): number of neurons of the hidden layers of the projector.
                pred_hidden_dim (int): number of neurons of the hidden layers of the predictor.
                temperature (float): temperature for the softmax in the contrastive loss.
                use_swa (bool): keep a running average (SWA) of the online backbone,
                    updated every swa_update_freq steps from swa_start_step on.
        """

        super().__init__(cfg)

        self.temperature: float = cfg.method_kwargs.temperature
        proj_hidden_dim: int = cfg.method_kwargs.proj_hidden_dim
        proj_output_dim: int = cfg.method_kwargs.proj_output_dim
        pred_hidden_dim: int = cfg.method_kwargs.pred_hidden_dim

        self.projector = self._build_mlp(3, self.features_dim, proj_hidden_dim, proj_output_dim)
        self.momentum_projector = self._build_mlp(
            3, self.features_dim, proj_hidden_dim, proj_output_dim
        )
        self.predictor = self._build_mlp(2, proj_output_dim, pred_hidden_dim, proj_output_dim)
        initialize_momentum_params(self.projector, self.momentum_projector)

        # SWA copy of the online backbone (tracked only, not used for training)
        self.use_swa: bool = cfg.method_kwargs.use_swa
        self.swa_start_step: int = int(cfg.method_kwargs.swa_start_step)
        self.swa_update_freq: int = int(cfg.method_kwargs.swa_update_freq)
        self.swa_backbone = self._build_swa(self.backbone) if self.use_swa else None

    def _build_mlp(self, num_layers, input_dim, mlp_dim, output_dim, last_bn=True):
        mlp = []
        for l in range(num_layers):
            dim1 = input_dim if l == 0 else mlp_dim
            dim2 = output_dim if l == num_layers - 1 else mlp_dim

            mlp.append(nn.Linear(dim1, dim2, bias=False))

            if l < num_layers - 1:
                mlp.append(nn.BatchNorm1d(dim2))
                mlp.append(nn.ReLU(inplace=True))
            elif last_bn:
                # follow SimCLR's design
                mlp.append(nn.BatchNorm1d(dim2, affine=False))

        return nn.Sequential(*mlp)

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        cfg = super(MoCoV3, MoCoV3).add_and_assert_specific_cfg(cfg)

        for key in ("proj_output_dim", "proj_hidden_dim", "pred_hidden_dim", "temperature"):
            assert not omegaconf.OmegaConf.is_missing(cfg, f"method_kwargs.{key}"), key

        cfg.method_kwargs.use_swa = omegaconf_select(cfg, "method_kwargs.use_swa", False)
        cfg.method_kwargs.swa_start_step = omegaconf_select(
            cfg, "method_kwargs.swa_start_step", 1000
        )
        cfg.method_kwargs.swa_update_freq = omegaconf_select(
            cfg, "method_kwargs.swa_update_freq", 1
        )
        assert cfg.method_kwargs.swa_update_freq > 0
        return cfg

    @property
    def learnable_params(self) -> List[dict]:
        extra_learnable_params = [
            {"name": "projector", "params": self.projector.parameters()},
            {"name": "predictor", "params": self.predictor.parameters()},
        ]
        return super().learnable_params + extra_learnable_params

    @property
    def momentum_pairs(self) -> List[Tuple[Any, Any]]:
        return super().momentum_pairs + [(self.projector, self.momentum_projector)]

    def forward(self, X: torch.Tensor) -> Dict[str, Any]:
        out = super().forward(X)
        z = self.projector(out["feats"])
        q = self.predictor(z)
        out.update({"q": q, "z": z})
        return out

    @torch.no_grad()
    def momentum_forward(self, X: torch.Tensor) -> Dict:
        out = super().momentum_forward(X)
        out.update({"k": self.momentum_projector(out["feats"])})
        return out

    def training_step(self, batch: Sequence[Any], batch_idx: int) -> torch.Tensor:
        out = super().training_step(batch, batch_idx)
        class_loss = out["loss"]
        Q = out["q"]
        K = out["momentum_k"]

        contrastive_loss = mocov3_loss_func(
            Q[0], K[1], temperature=self.temperature
        ) + mocov3_loss_func(Q[1], K[0], temperature=self.temperature)

        self.log_dict({"train_contrastive_loss": contrastive_loss}, on_epoch=True, sync_dist=True)
        return contrastive_loss + class_loss

    @staticmethod
    def _build_swa(module: nn.Module) -> AveragedModel:
        swa_module = AveragedModel(module, use_buffers=True, avg_fn=_swa_avg_fn)
        swa_module.eval()
        for param in swa_module.parameters():
            param.requires_grad = False
        return swa_module

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """SWA update (if due), then the momentum update of the parent."""

        step = self.global_step
        if (
            self.use_swa
            and step >= self.swa_start_step
            and (step - self.swa_start_step) % self.swa_update_freq == 0
        ):
            self.swa_backbone.update_parameters(self.backbone)
        super().on_train_batch_end(outputs, batch, batch_idx)
