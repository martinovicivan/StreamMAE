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
# Modified for StreamMAE: video-stream sampler options (stream, DataDrop, IID).

import omegaconf
from omegaconf import OmegaConf

from solo.methods.base import BaseMethod
from solo.utils.checkpointer import StepCheckpointer
from solo.utils.misc import omegaconf_select


def _sampler(data: omegaconf.DictConfig) -> str:
    """Training sampler selected by the data options (exactly one must apply)."""

    if data.uniform_ddp_sampler:
        if data.videoframe_cont or data.datadrop:
            raise ValueError("data.uniform_ddp_sampler (IID) excludes videoframe_cont and datadrop")
        return "iid"
    if not data.videoframe_cont:
        raise ValueError(
            "Choose a sampler: data.videoframe_cont=true (stream, optionally with "
            "data.datadrop=true) or data.uniform_ddp_sampler=true (IID)."
        )
    return "datadrop" if data.datadrop else "stream"


def add_and_assert_dataset_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
    """Adds default values / checks of the video-frame data options."""

    assert not OmegaConf.is_missing(cfg, "data.train_path")
    data = cfg.data
    data.videoframe_cities = omegaconf_select(cfg, "data.videoframe_cities", None)
    # samplers (solo.data.pretrain_dataloader.prepare_dataloader)
    data.videoframe_cont = omegaconf_select(cfg, "data.videoframe_cont", False)
    data.sliding_delta = omegaconf_select(cfg, "data.sliding_delta", None)
    data.datadrop = omegaconf_select(cfg, "data.datadrop", False)
    data.datadrop_window = omegaconf_select(cfg, "data.datadrop_window", 0)
    data.datadrop_min_fill = omegaconf_select(cfg, "data.datadrop_min_fill", 0)
    data.datadrop_seed = omegaconf_select(cfg, "data.datadrop_seed", cfg.seed)
    data.uniform_ddp_sampler = omegaconf_select(cfg, "data.uniform_ddp_sampler", False)
    data.uniform_ddp_num_batches = omegaconf_select(cfg, "data.uniform_ddp_num_batches", 0)
    data.sampler = _sampler(data)
    return cfg


def add_and_assert_wandb_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
    """Adds default values of the W&B options."""

    cfg.wandb = omegaconf_select(cfg, "wandb", {})
    cfg.wandb.enabled = omegaconf_select(cfg, "wandb.enabled", False)
    cfg.wandb.entity = omegaconf_select(cfg, "wandb.entity", None)
    cfg.wandb.project = omegaconf_select(cfg, "wandb.project", "streammae")
    cfg.wandb.offline = omegaconf_select(cfg, "wandb.offline", False)
    return cfg


def add_and_assert_lightning_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
    """Adds default values of the run / Lightning options."""

    cfg.resume_from_checkpoint = omegaconf_select(cfg, "resume_from_checkpoint", None)
    cfg.resume_args_path = omegaconf_select(cfg, "resume_args_path", None)
    cfg.strategy = omegaconf_select(cfg, "strategy", None)
    cfg.num_nodes = omegaconf_select(cfg, "num_nodes", 1)
    # the samplers and the checkpoint schedule assume a single pass over the stream
    assert cfg.max_epochs == 1, "max_epochs must be 1 (one pass over the stream)"
    return cfg


def _num_devices(devices) -> int:
    if isinstance(devices, int):
        return devices
    if isinstance(devices, (list, omegaconf.ListConfig)):
        return len(devices)
    raise ValueError(f"devices must be an int or a list of GPU ids, got {devices!r}")


def parse_cfg(cfg: omegaconf.DictConfig):
    cfg.seed = omegaconf_select(cfg, "seed", 5)
    cfg = StepCheckpointer.add_and_assert_specific_cfg(cfg)
    cfg = add_and_assert_dataset_cfg(cfg)
    cfg = add_and_assert_wandb_cfg(cfg)
    cfg = add_and_assert_lightning_cfg(cfg)
    if cfg.optimizer.name not in BaseMethod._OPTIMIZERS:
        raise ValueError(f"optimizer.name must be one of {list(BaseMethod._OPTIMIZERS)}")

    # number of large / small crops (crops of the first pipeline's size are large)
    big_size = cfg.augmentations[0].crop_size
    num_large_crops = num_small_crops = 0
    for pipeline in cfg.augmentations:
        if big_size == pipeline.crop_size:
            num_large_crops += pipeline.num_crops
        else:
            num_small_crops += pipeline.num_crops
    cfg.data.num_large_crops = num_large_crops
    cfg.data.num_small_crops = num_small_crops

    # linear lr scaling with the global batch size: lr = base lr * global batch / 256
    scale_factor = cfg.optimizer.batch_size * _num_devices(cfg.devices) * cfg.num_nodes / 256
    cfg.optimizer.lr = cfg.optimizer.lr * scale_factor

    # extra optimizer kwargs
    cfg.optimizer.kwargs = omegaconf_select(cfg, "optimizer.kwargs", {})
    if cfg.optimizer.name == "sgd":
        cfg.optimizer.kwargs.momentum = omegaconf_select(cfg, "optimizer.kwargs.momentum", 0.9)
    elif cfg.optimizer.name == "adamw":
        cfg.optimizer.kwargs.betas = omegaconf_select(
            cfg, "optimizer.kwargs.betas", [0.9, 0.999]
        )

    return cfg
