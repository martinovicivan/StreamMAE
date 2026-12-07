# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: linear semantic segmentation with solo-learn ViTs, --output_dir option.

import os
from types import MethodType
import logging
import warnings

# Silence two harmless deprecation warnings.
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", message=r"`torch.cuda.amp.GradScaler\(args...\)` is deprecated")

import torch
from lightning.pytorch import cli
from lightning.pytorch.callbacks import ModelSummary
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from lightning.pytorch.loops.fetchers import _DataFetcher, _DataLoaderIterDataFetcher

from training.lightning_module import LightningModule
from datasets.lightning_data_module import LightningDataModule


def _should_check_val_fx(self: _TrainingEpochLoop, data_fetcher: _DataFetcher) -> bool:
    if not self._should_check_val_epoch():
        return False

    is_infinite_dataset = self.trainer.val_check_batch == float("inf")
    is_last_batch = self.batch_progress.is_last_batch
    if is_last_batch and (
        is_infinite_dataset or isinstance(data_fetcher, _DataLoaderIterDataFetcher)
    ):
        return True

    if self.trainer.should_stop and self.trainer.fit_loop._can_stop_early:
        return True

    is_val_check_batch = is_last_batch
    if isinstance(self.trainer.limit_train_batches, int) and is_infinite_dataset:
        is_val_check_batch = (
            self.batch_idx + 1
        ) % self.trainer.limit_train_batches == 0
    elif self.trainer.val_check_batch != float("inf"):
        if self.trainer.check_val_every_n_epoch is not None:
            is_val_check_batch = (
                self.batch_idx + 1
            ) % self.trainer.val_check_batch == 0
        else:
            # For iteration-based validation, count global steps instead of batches.
            is_val_check_batch = (
                self.global_step
            ) % self.trainer.val_check_batch == 0 and not self._should_accumulate()

    return is_val_check_batch


class LightningCLI(cli.LightningCLI):
    def __init__(self, *args, **kwargs):
        logging.getLogger().setLevel(logging.INFO)
        torch.set_float32_matmul_precision("medium")
        torch._dynamo.config.suppress_errors = True  # type: ignore

        super().__init__(*args, **kwargs)

    def add_arguments_to_parser(self, parser):
        parser.add_argument("--root", type=str)
        parser.link_arguments("root", "data.init_args.root")

        # Directory for logger output and checkpoints.
        parser.add_argument("--output_dir", type=str, default=".")
        parser.link_arguments("output_dir", "trainer.logger.init_args.save_dir")

        parser.add_argument("--no_compile", action="store_true")
        parser.add_argument(
            "--disable_wandb",
            action="store_true",
            help="Disable Weights & Biases logging (sets trainer.logger=false).",
        )

        parser.link_arguments("trainer.devices", "data.init_args.devices")

        parser.link_arguments(
            "data.init_args.num_classes", "model.init_args.num_classes"
        )
        parser.link_arguments(
            "data.init_args.num_classes",
            "model.init_args.network.init_args.num_classes",
        )

        parser.link_arguments(
            "data.init_args.num_metrics", "model.init_args.num_metrics"
        )

        parser.link_arguments("data.init_args.ignore_idx", "model.init_args.ignore_idx")

        parser.link_arguments("data.init_args.img_size", "model.init_args.img_size")
        parser.link_arguments(
            "data.init_args.img_size", "model.init_args.network.init_args.img_size"
        )

    def before_instantiate_classes(self) -> None:
        subcfg = self.config[self.config["subcommand"]]  # type: ignore[index]
        if bool(getattr(subcfg, "disable_wandb", False)):
            os.environ["WANDB_MODE"] = "disabled"
            subcfg.trainer.logger = False
            logging.info("W&B disabled via --disable_wandb.")

    def fit(self, model, **kwargs):
        self.trainer.fit_loop.epoch_loop._should_check_val_fx = MethodType(
            _should_check_val_fx, self.trainer.fit_loop.epoch_loop
        )

        if not self.config[self.config["subcommand"]]["no_compile"]:  # type: ignore
            model = torch.compile(model)

        self.trainer.fit(model, **kwargs)  # type: ignore


def cli_main():
    LightningCLI(
        LightningModule,
        LightningDataModule,
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_callback=None,
        seed_everything_default=0,
        trainer_defaults={
            "precision": "16-mixed",
            "log_every_n_steps": 1,
            "enable_model_summary": False,
            "callbacks": [ModelSummary(max_depth=2)],
            "devices": 1,
            "accumulate_grad_batches": 16,
        },
    )


if __name__ == "__main__":
    cli_main()
