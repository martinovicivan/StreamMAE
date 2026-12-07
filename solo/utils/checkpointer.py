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
# Modified for StreamMAE: step-based checkpoints for single-epoch runs.

import json
import os
from pathlib import Path
from typing import Optional, Union

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from omegaconf import DictConfig, OmegaConf

from solo.utils.misc import omegaconf_select


class StepCheckpointer(Callback):
    def __init__(
        self,
        cfg: DictConfig,
        logdir: Union[str, Path] = Path("trained_models"),
        num_savings: int = 1,
        keep_prev: bool = False,
        latest_step_frequency: int = -1,
        latest_step_logdir: Optional[Union[str, Path]] = None,
    ):
        """Writes <logdir>/<run id>/args.json and checkpoints of a (single-epoch) run.

        Args:
            cfg (DictConfig): run config (stored as args.json).
            logdir (Union[str, Path]): base directory. The run id (logger version) is appended.
            num_savings (int): number of checkpoints kept over the run. With num_savings=n
                they are written after every 1/n of the training batches (the last one at
                the end of training). Defaults to 1 (only the final checkpoint).
            keep_prev (bool): keep earlier checkpoints (implied by num_savings > 1).
            latest_step_frequency (int): if > 0, additionally keep one rolling checkpoint
                (last_<step>.ckpt, for resuming) updated every that many steps.
            latest_step_logdir (Optional[Union[str, Path]]): base directory of the rolling
                checkpoint. Defaults to logdir.
        """

        super().__init__()

        assert num_savings >= 1, "checkpoint.num_savings must be >= 1"
        self.cfg = cfg
        self.logdir = Path(logdir)
        self.num_savings = num_savings
        self.keep_prev = keep_prev or num_savings > 1
        self.latest_step_frequency = int(latest_step_frequency)
        self.latest_step_logdir = (
            Path(latest_step_logdir) if latest_step_logdir is not None else self.logdir
        )
        # global_step only advances after an optimizer update. With gradient accumulation
        # it is unchanged for several micro-batches, so save at most once per step.
        self._last_batch_start_global_step: Optional[int] = None

    @staticmethod
    def add_and_assert_specific_cfg(cfg: DictConfig) -> DictConfig:
        """Adds default values of the checkpoint options."""

        cfg.checkpoint = omegaconf_select(cfg, "checkpoint", default={})
        cfg.checkpoint.enabled = omegaconf_select(cfg, "checkpoint.enabled", default=False)
        cfg.checkpoint.dir = omegaconf_select(cfg, "checkpoint.dir", default="trained_models")
        cfg.checkpoint.num_savings = omegaconf_select(cfg, "checkpoint.num_savings", default=1)
        cfg.checkpoint.keep_prev = omegaconf_select(cfg, "checkpoint.keep_prev", default=False)
        cfg.checkpoint.latest_step_frequency = omegaconf_select(
            cfg, "checkpoint.latest_step_frequency", default=-1
        )
        cfg.checkpoint.latest_step_logdir = omegaconf_select(
            cfg, "checkpoint.latest_step_logdir", default=None
        )
        return cfg

    def initial_setup(self, trainer: pl.Trainer):
        """Creates <logdir>/<run id> and refuses to overwrite another run's folder."""

        assert trainer.logger is not None, "StepCheckpointer needs a logger (its version is the run id)"
        version = str(trainer.logger.version)
        self.wandb_run_id = version
        self.path = self.logdir / version
        self.ckpt_placeholder = f"{self.cfg.name}-{version}" + "-step={}-ep={}.ckpt"
        self.last_ckpt: Optional[Path] = None
        self.latest_step_path: Optional[Path] = None
        self.last_latest_step_ckpt: Optional[Path] = None
        if self.latest_step_frequency > 0:
            self.latest_step_path = self.latest_step_logdir / version

        if trainer.is_global_zero:
            if (self.path / "args.json").exists() and trainer.ckpt_path is None:
                raise FileExistsError(
                    f"{self.path} already holds a run. Set another run id (STREAMMAE_RUN_ID) "
                    "or resume it with resume_from_checkpoint / resume_args_path."
                )
            os.makedirs(self.path, exist_ok=True)
            if self.latest_step_path is not None:
                os.makedirs(self.latest_step_path, exist_ok=True)

    def save_args(self, trainer: pl.Trainer):
        """Stores the run config as args.json."""

        if trainer.is_global_zero:
            args = OmegaConf.to_container(self.cfg)
            args["wandb_run_id"] = self.wandb_run_id
            for path in (self.path, self.latest_step_path):
                if path is not None:
                    with open(path / "args.json", "w") as f:
                        json.dump(args, f)

    def save(self, trainer: pl.Trainer):
        """Saves the current checkpoint (and removes the previous one unless keep_prev)."""

        ckpt = self.path / self.ckpt_placeholder.format(trainer.global_step, trainer.current_epoch)
        trainer.save_checkpoint(ckpt)
        if trainer.is_global_zero and self.last_ckpt and self.last_ckpt != ckpt and not self.keep_prev:
            os.remove(self.last_ckpt)
        self.last_ckpt = ckpt

    def save_latest_step(self, trainer: pl.Trainer):
        """Saves/overwrites the rolling latest-step checkpoint."""

        ckpt = self.latest_step_path / f"last_{trainer.global_step}.ckpt"
        trainer.save_checkpoint(ckpt)
        if (
            trainer.is_global_zero
            and self.last_latest_step_ckpt is not None
            and self.last_latest_step_ckpt != ckpt
            and self.last_latest_step_ckpt.exists()
        ):
            os.remove(self.last_latest_step_ckpt)
        self.last_latest_step_ckpt = ckpt

    def on_train_start(self, trainer: pl.Trainer, _):
        self._last_batch_start_global_step = None
        # intermediate checkpoints after k/num_savings of the training batches (k < num_savings),
        # and the last one at the end of training
        assert self.num_savings == 1 or trainer.accumulate_grad_batches == 1, (
            "num_savings > 1 counts optimizer steps in batches (no gradient accumulation)"
        )
        interval = max(1, trainer.num_training_batches // self.num_savings)
        self._saving_steps = {k * interval for k in range(1, self.num_savings)}
        self.initial_setup(trainer)
        self.save_args(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer, _):
        self.save(trainer)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if self._last_batch_start_global_step == step or step == 0:
            return
        self._last_batch_start_global_step = step

        if self.latest_step_frequency > 0 and step % self.latest_step_frequency == 0:
            self.save_latest_step(trainer)
        if step in self._saving_steps:
            self.save(trainer)
