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
# Adapted from solo-learn's main_pretrain.py (https://github.com/vturrisi/solo-learn).
# Modified for StreamMAE: video-frame stream samplers and an offline kNN probe.

"""Self-supervised pretraining on video-frame streams.

Example::

    python main_pretrain.py --config-path configs/pretrain \
        --config-name streammae/vit_small_wt_london \
        data.train_path=/path/to/lmdbs
"""

import collections
import inspect
import json
import os
import time
import uuid
import warnings
from typing import Any, List, Optional, Tuple

# Harmless messages of the pinned library versions (lightning 2.1 / torch 2.7).
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", message=r"`torch.cuda.amp.GradScaler\(args...\)` is deprecated")
warnings.filterwarnings("ignore", message="No device id is provided via `init_process_group`")
# the kNN accuracy is computed and logged on rank 0 only (see solo/callbacks/knn.py)
warnings.filterwarnings("ignore", message=r"It is recommended to use `self.log\('knn_acc")

import hydra
import omegaconf
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies.ddp import DDPStrategy
from omegaconf import DictConfig, OmegaConf

from solo.args.pretrain import parse_cfg
from solo.callbacks.knn import configure_offline_knn
from solo.data.pretrain_dataloader import (
    FullTransformPipeline,
    NCropAugmentation,
    build_transform_pipeline,
    prepare_dataloader,
    prepare_videoframe_dataset,
)
from solo.methods import METHODS
from solo.utils.checkpointer import StepCheckpointer
from solo.utils.misc import make_contiguous

# Lightning checkpoints contain OmegaConf objects (e.g. optimizer betas), so allow
# them when torch>=2.6 loads checkpoints with weights_only=True on resume.
torch.serialization.add_safe_globals(
    [
        omegaconf.listconfig.ListConfig,
        omegaconf.base.ContainerMetadata,
        Any,
        list,
        tuple,
        dict,
        collections.defaultdict,
        int,
        omegaconf.dictconfig.DictConfig,
        omegaconf.nodes.AnyNode,
        omegaconf.base.Metadata,
    ]
)

# Keys that must agree between the run being resumed and the current config.
SHOULD_MATCH_FOR_RESUMING = (
    "method",
    "backbone.name",
    "optimizer.batch_size",
    "optimizer.lr",
    "data.videoframe_step",
    "data.videoframe_cities",
    "data.sliding_delta",
    "data.sampler",
    "data.datadrop_window",
    "data.datadrop_min_fill",
    "data.datadrop_seed",
    "data.uniform_ddp_num_batches",
    "devices",
    "num_nodes",
    "seed",
)

# data.<config key> -> VideoFrameStepDataset argument (unset keys keep the dataset defaults)
_VIDEOFRAME_KWARGS = {
    "videoframe_backend": "source_backend",
    "videoframe_cache_size": "cache_size",
    "videoframe_cities": "city_dirs",
    "videoframe_cache_prev_patch_l1": "cache_prev_patch_l1",
    "videoframe_prev_patch_l1_patch_size": "prev_patch_l1_patch_size",
    "videoframe_motion_crop_enabled": "motion_crop_enabled",
    "videoframe_motion_crop_num_candidates": "motion_crop_num_candidates",
    "videoframe_motion_crop_window_height_patches": "motion_crop_window_height_patches",
    "videoframe_motion_crop_window_width_patches": "motion_crop_window_width_patches",
    "videoframe_motion_crop_apply_fraction": "motion_crop_apply_fraction",
    "videoframe_motion_crop_seed": "motion_crop_seed",
}


def initialize_config(cfg: DictConfig) -> DictConfig:
    # hydra configs are read-only, so unlock them. parse_cfg adds defaults and derived values
    OmegaConf.set_struct(cfg, False)
    OmegaConf.resolve(cfg)  # store concrete paths (not ${oc.env:...}) in args.json
    cfg = parse_cfg(cfg)
    seed_everything(cfg.seed)
    assert cfg.method in METHODS, f"Choose from {list(METHODS.keys())}"
    if cfg.data.num_large_crops != 2:
        assert cfg.method == "mae", "This method needs two large crops."
    return cfg


def instantiate_model(cfg: DictConfig) -> torch.nn.Module:
    model = METHODS[cfg.method](cfg)
    make_contiguous(model)
    # can provide up to ~20% speed up
    if not cfg.performance.disable_channel_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def resolve_checkpoint(cfg: DictConfig) -> Tuple[Optional[str], int]:
    """Checkpoint to resume from (resume_from_checkpoint) and its number of finished steps.

    The run's args.json (resume_args_path, default: next to the checkpoint) must match the
    current config on SHOULD_MATCH_FOR_RESUMING. The run id (W&B run and checkpoint
    folder) is continued.
    """
    ckpt_path, args_path = cfg.resume_from_checkpoint, cfg.resume_args_path
    # not stored in the args.json of the resumed run
    del cfg.resume_from_checkpoint
    del cfg.resume_args_path
    if ckpt_path is None:
        if args_path is not None:
            raise ValueError("resume_args_path is set but resume_from_checkpoint is not.")
        return None, 0
    if args_path is None:
        args_path = os.path.join(os.path.dirname(ckpt_path), "args.json")
    if not os.path.isfile(args_path):
        raise FileNotFoundError(f"args.json of the resumed run not found ({args_path}). Set resume_args_path.")
    with open(args_path, "r") as f:
        saved_cfg = OmegaConf.create(json.load(f))
    for key in SHOULD_MATCH_FOR_RESUMING:
        current = OmegaConf.select(cfg, key, default=None)
        saved = OmegaConf.select(saved_cfg, key, default=None)
        if current != saved:
            raise ValueError(f"Config mismatch for '{key}': current {current!r} vs saved {saved!r}.")
    cfg.wandb_run_id = saved_cfg.wandb_run_id

    print(f"Resuming from checkpoint: '{ckpt_path}'")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # consumed training micro-batches (= global_step without gradient accumulation)
    progress = ckpt["loops"]["fit_loop"]["epoch_loop.batch_progress"]["total"]["completed"]
    return ckpt_path, int(progress)


def build_train_loader(cfg: DictConfig, start_step: int) -> torch.utils.data.DataLoader:
    transform = FullTransformPipeline(
        [NCropAugmentation(build_transform_pipeline(aug), aug.num_crops) for aug in cfg.augmentations]
    )
    data = cfg.data
    videoframe_kwargs = {arg: data[key] for key, arg in _VIDEOFRAME_KWARGS.items() if key in data}
    train_dataset = prepare_videoframe_dataset(
        data.train_path,
        transform,
        step=data.videoframe_step,
        batch_size=cfg.optimizer.batch_size,
        **videoframe_kwargs,
    )
    return prepare_dataloader(
        train_dataset,
        sampler=data.sampler,
        batch_size=cfg.optimizer.batch_size,
        num_workers=data.num_workers,
        seed=data.datadrop_seed if data.sampler == "datadrop" else cfg.seed,
        delta=data.sliding_delta,
        start_step=start_step,
        datadrop_window=data.datadrop_window,
        datadrop_min_fill=data.datadrop_min_fill,
        # frames scored against their predecessor need it in the DataDrop window
        datadrop_require_prev_in_window=bool(data.get("videoframe_cache_prev_patch_l1", False)),
        iid_num_batches=data.uniform_ddp_num_batches,
    )


def build_logger(cfg: DictConfig, wandb_run_id: Optional[str], start_step: int):
    if cfg.wandb.enabled:
        from lightning.pytorch.loggers.wandb import WandbLogger

        logger = WandbLogger(
            name=cfg.name,
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            offline=cfg.wandb.offline,
            resume="allow" if wandb_run_id else None,
            id=wandb_run_id,
        )
        logger.log_hyperparams(OmegaConf.to_container(cfg))
        return logger
    # Run id (checkpoints go to <checkpoint.dir>/<method>/<id>), set in the environment so
    # that DDP ranks spawned by Lightning inherit it.
    run_id = wandb_run_id or os.environ.setdefault("STREAMMAE_RUN_ID", uuid.uuid4().hex[:8])
    # every resume attempt logs to its own CSV file (Lightning cannot append to a CSV with
    # different columns). Checkpoints stay in the same <id> folder
    log_dir = cfg.get("log_dir", "logs")
    if start_step:
        log_dir = os.path.join(log_dir, f"resumed_from_{start_step}_{time.strftime('%Y%m%d-%H%M%S')}")
    return CSVLogger(save_dir=log_dir, name=cfg.name, version=run_id)


def configure_callbacks_and_logger(cfg: DictConfig, wandb_run_id: Optional[str], start_step: int = 0):
    callbacks: List[Callback] = []
    if cfg.checkpoint.enabled:
        callbacks.append(
            StepCheckpointer(
                cfg,
                logdir=os.path.join(cfg.checkpoint.dir, cfg.method),
                num_savings=cfg.checkpoint.num_savings,
                keep_prev=cfg.checkpoint.keep_prev,
                latest_step_frequency=cfg.checkpoint.latest_step_frequency,
                latest_step_logdir=cfg.checkpoint.latest_step_logdir,
            )
        )
    logger = build_logger(cfg, wandb_run_id, start_step)
    callbacks.append(LearningRateMonitor(logging_interval="step"))
    # offline ImageNet-100 kNN probe during pretraining
    configure_offline_knn(cfg, callbacks)
    return callbacks, logger


def build_trainer(cfg: DictConfig, callbacks: List[Callback], logger) -> Trainer:
    trainer_kwargs = OmegaConf.to_container(cfg)
    valid_kwargs = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = {k: trainer_kwargs[k] for k in valid_kwargs if k in trainer_kwargs}
    trainer_kwargs.update(
        {
            "logger": logger,
            "callbacks": callbacks,
            "enable_checkpointing": False,
            "strategy": DDPStrategy(find_unused_parameters=False) if cfg.strategy == "ddp" else cfg.strategy,
            # the video samplers shard the global batch across ranks themselves
            "use_distributed_sampler": False,
        }
    )
    return Trainer(**trainer_kwargs)


@hydra.main(version_base="1.2")
def main(cfg: DictConfig):
    cfg = initialize_config(cfg)

    model = instantiate_model(cfg)
    n_params = sum(p.numel() for p in model.backbone.parameters()) / 1e6
    print(f"{cfg.method} {cfg.backbone.name} ({n_params:.1f}M encoder parameters), run '{cfg.name}'")

    ckpt_path, start_step = resolve_checkpoint(cfg)
    wandb_run_id = cfg.get("wandb_run_id", None)  # set from resume_args_path on resume
    train_loader = build_train_loader(cfg, start_step)

    callbacks, logger = configure_callbacks_and_logger(cfg, wandb_run_id, start_step)
    trainer = build_trainer(cfg, callbacks, logger)
    trainer.fit(model, train_loader, ckpt_path=ckpt_path)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
