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
# Modified for StreamMAE: ViT backbones, unlabeled frames, step-based schedulers.

from typing import Any, Dict, List, Sequence, Tuple

import lightning.pytorch as pl
import omegaconf
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LinearLR

from solo.backbones import vit_base, vit_large, vit_small, vit_tiny
from solo.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from solo.utils.misc import omegaconf_select
from solo.utils.momentum import MomentumUpdater, initialize_momentum_params


class BaseMethod(pl.LightningModule):
    _BACKBONES = {
        "vit_tiny": vit_tiny,
        "vit_small": vit_small,
        "vit_base": vit_base,
        "vit_large": vit_large,
    }
    _OPTIMIZERS = {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
    }
    _SCHEDULERS = ("linear_iter-based", "warmup_cosine_step")

    def __init__(self, cfg: omegaconf.DictConfig):
        """Shared backbone, optimizer / scheduler and multi-crop training step of all methods.

        Cfg structure: backbone.{name, kwargs}, optimizer.{name, batch_size, lr,
        weight_decay, kwargs}, scheduler.{name, interval, warmup_start_lr, min_lr,
        linear_start_factor, linear_warmup_proportion}, data.{num_large_crops,
        num_small_crops}, max_epochs, accumulate_grad_batches,
        performance.disable_channel_last.
        """

        super().__init__()

        cfg = self.add_and_assert_specific_cfg(cfg)
        self.cfg: omegaconf.DictConfig = cfg

        # backbone
        self.backbone_args: Dict[str, Any] = cfg.backbone.kwargs
        assert cfg.backbone.name in self._BACKBONES, f"unknown backbone {cfg.backbone.name}"
        self.base_model = self._BACKBONES[cfg.backbone.name]
        self.backbone_name: str = cfg.backbone.name
        self.backbone: nn.Module = self.base_model(cfg.method, **self.backbone_args.copy())
        self.features_dim: int = self.backbone.num_features

        # unused, kept so that weight initialisation matches the released models
        nn.Linear(self.features_dim, 1)
        self.classifier: nn.Module = nn.Identity()

        # training
        self.max_epochs: int = cfg.max_epochs
        self.accumulate_grad_batches: int = cfg.accumulate_grad_batches

        # optimizer
        self.optimizer: str = cfg.optimizer.name
        assert self.optimizer in self._OPTIMIZERS, f"unknown optimizer {self.optimizer}"
        self.lr: float = cfg.optimizer.lr
        self.weight_decay: float = cfg.optimizer.weight_decay
        self.extra_optimizer_args: Dict[str, Any] = cfg.optimizer.kwargs

        # scheduler
        self.scheduler: str = cfg.scheduler.name
        assert self.scheduler in self._SCHEDULERS, f"unknown scheduler {self.scheduler}"
        self.min_lr: float = cfg.scheduler.min_lr
        self.warmup_start_lr: float = cfg.scheduler.warmup_start_lr
        self.scheduler_interval: str = cfg.scheduler.interval
        assert self.scheduler_interval == "step", "the schedulers are defined per step"
        self.scheduler_linear_start_factor: float = cfg.scheduler.linear_start_factor
        self.scheduler_linear_warmup_proportion: float = cfg.scheduler.linear_warmup_proportion

        # scale the learning rates linearly with gradient accumulation
        self.lr = self.lr * self.accumulate_grad_batches
        self.min_lr = self.min_lr * self.accumulate_grad_batches
        self.warmup_start_lr = self.warmup_start_lr * self.accumulate_grad_batches

        # crops
        self.num_large_crops: int = cfg.data.num_large_crops
        self.num_small_crops: int = cfg.data.num_small_crops
        self.num_crops: int = self.num_large_crops + self.num_small_crops
        self.multicrop: bool = self.num_small_crops != 0

        self.no_channel_last = cfg.performance.disable_channel_last

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        """Adds method specific default values/checks for config."""

        cfg.backbone.kwargs = omegaconf_select(cfg, "backbone.kwargs", {})
        cfg.optimizer.kwargs = omegaconf_select(cfg, "optimizer.kwargs", {})
        cfg.accumulate_grad_batches = omegaconf_select(cfg, "accumulate_grad_batches", 1)
        assert isinstance(cfg.accumulate_grad_batches, int) and cfg.accumulate_grad_batches >= 1

        cfg.scheduler.min_lr = omegaconf_select(cfg, "scheduler.min_lr", 0.0)
        cfg.scheduler.warmup_start_lr = omegaconf_select(cfg, "scheduler.warmup_start_lr", 3e-5)
        cfg.scheduler.interval = omegaconf_select(cfg, "scheduler.interval", "step")
        cfg.scheduler.linear_start_factor = omegaconf_select(
            cfg, "scheduler.linear_start_factor", 0.1
        )
        cfg.scheduler.linear_warmup_proportion = omegaconf_select(
            cfg, "scheduler.linear_warmup_proportion", 0.1
        )

        cfg.performance = omegaconf_select(cfg, "performance", {})
        cfg.performance.disable_channel_last = omegaconf_select(
            cfg, "performance.disable_channel_last", False
        )

        cfg.method_kwargs = omegaconf_select(cfg, "method_kwargs", {})
        return cfg

    @property
    def learnable_params(self) -> List[Dict[str, Any]]:
        return [{"name": "backbone", "params": self.backbone.parameters()}]

    def configure_optimizers(self) -> Tuple[List, List]:
        optimizer = self._OPTIMIZERS[self.optimizer](
            self.learnable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            **self.extra_optimizer_args,
        )

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(self.scheduler_linear_warmup_proportion * total_steps)
        if self.scheduler == "warmup_cosine_step":
            # linear warm-up from warmup_start_lr, then cosine decay to min_lr
            scheduler = LinearWarmupCosineAnnealingLR(
                optimizer,
                warmup_epochs=warmup_steps,
                max_epochs=total_steps,
                warmup_start_lr=self.warmup_start_lr if warmup_steps > 0 else self.lr,
                eta_min=self.min_lr,
            )
        else:  # linear_iter-based: linear warm-up from lr * linear_start_factor, then constant
            scheduler = LinearLR(
                optimizer=optimizer,
                start_factor=self.scheduler_linear_start_factor,
                total_iters=warmup_steps,
            )
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, *_):
        optimizer.zero_grad(set_to_none=True)

    def forward(self, X) -> Dict:
        if not self.no_channel_last:
            X = X.to(memory_format=torch.channels_last)
        feats = self.backbone(X)
        return {"logits": self.classifier(feats.detach()), "feats": feats}

    def multicrop_forward(self, X: torch.tensor) -> Dict[str, Any]:
        if not self.no_channel_last:
            X = X.to(memory_format=torch.channels_last)
        return {"feats": self.backbone(X)}

    def base_training_step(self, X: torch.Tensor, targets: torch.Tensor) -> Dict:
        out = self(X)
        # frames are unlabeled, so there is no classification loss
        out["loss"] = torch.zeros((), device=targets.device)
        return out

    def training_step(self, batch: List[Any], batch_idx: int) -> Dict[str, Any]:
        """Forwards all crops (batch = [frame indices, [crops], targets])."""

        _, X, targets = batch
        X = X if isinstance(X, (list, tuple)) else [X]
        assert len(X) == self.num_crops, f"expected {self.num_crops} crops, got {len(X)}"

        outs = [self.base_training_step(x, targets) for x in X[: self.num_large_crops]]
        outs = {k: [out[k] for out in outs] for k in outs[0].keys()}

        if self.multicrop:
            multicrop_outs = [self.multicrop_forward(x) for x in X[self.num_large_crops :]]
            for k in multicrop_outs[0].keys():
                outs[k] = outs.get(k, []) + [out[k] for out in multicrop_outs]

        outs["loss"] = sum(outs["loss"]) / self.num_large_crops
        return outs


class BaseMomentumMethod(BaseMethod):
    def __init__(self, cfg: omegaconf.DictConfig):
        """Adds a momentum backbone updated by an exponential moving average. Its
        coefficient tau follows a cosine schedule from momentum.base_tau to momentum.final_tau.
        """

        super().__init__(cfg)

        self.momentum_backbone: nn.Module = self.base_model(cfg.method, **self.backbone_args.copy())
        initialize_momentum_params(self.backbone, self.momentum_backbone)
        self.momentum_updater = MomentumUpdater(cfg.momentum.base_tau, cfg.momentum.final_tau)

    @property
    def momentum_pairs(self) -> List[Tuple[Any, Any]]:
        return [(self.backbone, self.momentum_backbone)]

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        cfg = super(BaseMomentumMethod, BaseMomentumMethod).add_and_assert_specific_cfg(cfg)
        cfg.momentum.base_tau = omegaconf_select(cfg, "momentum.base_tau", 0.99)
        cfg.momentum.final_tau = omegaconf_select(cfg, "momentum.final_tau", 1.0)
        return cfg

    def on_train_start(self):
        self.last_step = self.trainer.global_step
        if self.last_step > 0:  # resumed run: EMA coefficient of the restored step
            self.momentum_updater.update_tau(
                cur_step=self.last_step, max_steps=self.trainer.estimated_stepping_batches
            )

    @torch.no_grad()
    def momentum_forward(self, X: torch.Tensor) -> Dict[str, Any]:
        if not self.no_channel_last:
            X = X.to(memory_format=torch.channels_last)
        return {"feats": self.momentum_backbone(X)}

    def training_step(self, batch: List[Any], batch_idx: int) -> Dict[str, Any]:
        """Adds the momentum outputs of the large crops as momentum_<key> lists."""

        outs = super().training_step(batch, batch_idx)
        _, X, _ = batch
        X = X if isinstance(X, (list, tuple)) else [X]
        momentum_outs = [self.momentum_forward(x) for x in X[: self.num_large_crops]]
        outs.update({"momentum_" + k: [o[k] for o in momentum_outs] for k in momentum_outs[0]})
        return outs

    def on_train_batch_end(self, outputs: Dict[str, Any], batch: Sequence[Any], batch_idx: int):
        """EMA update of the momentum pairs after every optimizer step."""

        if self.trainer.global_step > self.last_step:
            for mp in self.momentum_pairs:
                self.momentum_updater.update(*mp)
            self.log("tau", self.momentum_updater.cur_tau)
            self.momentum_updater.update_tau(
                cur_step=self.trainer.global_step,
                max_steps=self.trainer.estimated_stepping_batches,
            )
        self.last_step = self.trainer.global_step
