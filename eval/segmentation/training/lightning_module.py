# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: semantic segmentation with a fine-tuned encoder only, results txt output.

import math
import os
import re
import lightning
import torch
import torch.nn as nn
from torch.optim import AdamW
from torchmetrics.classification import MulticlassJaccardIndex
from torch.nn.functional import interpolate
from torchvision.transforms.v2.functional import resize


class LightningModule(lightning.LightningModule):
    def __init__(
        self,
        img_size: tuple[int, int],
        network: nn.Module,
        weight_decay: float,
        lr: float,
        lr_multiplier_encoder: float,
        save_results_txt: bool = False,
        results_txt_dir: str = "",
        results_txt_name: str = "",
    ):
        super().__init__()

        self.img_size = img_size
        self.network = network
        self.lr = lr
        self.weight_decay = weight_decay
        self.lr_multiplier_encoder = lr_multiplier_encoder
        self.save_results_txt = bool(save_results_txt)
        self.results_txt_dir = results_txt_dir
        self.results_txt_name = results_txt_name

        # Fine-tune the whole encoder, including fixed sin-cos position embeddings.
        for param in self.network.encoder.parameters():
            param.requires_grad = True

        self.log = torch.compiler.disable(self.log)  # type: ignore

    def init_metrics_semantic(self, num_classes, ignore_idx, num_metrics):
        self.metrics = nn.ModuleList(
            [
                MulticlassJaccardIndex(
                    num_classes=num_classes,
                    validate_args=False,
                    ignore_index=ignore_idx,
                    average=None,
                )
                for _ in range(num_metrics)
            ]
        )

    @torch.compiler.disable
    def update_metrics(
        self, preds: list[torch.Tensor], targets: list[torch.Tensor], dataloader_idx
    ):
        for i in range(len(preds)):
            self.metrics[dataloader_idx].update(
                preds[i][None, ...], targets[i][None, ...]
            )

    def forward(self, imgs):
        x = imgs / 255.0

        output = self.network(x)

        return output

    def on_train_batch_start(self, _, batch_idx):
        for i, param_group in enumerate(self.trainer.optimizers[0].param_groups):
            self.log(
                f"group_{i}_lr_{len(param_group['params'])}",
                param_group["lr"],
                on_step=True,
            )

    def on_save_checkpoint(self, checkpoint):
        checkpoint["state_dict"] = {
            k.replace("._orig_mod", ""): v for k, v in checkpoint["state_dict"].items()
        }

    def validation_step(self, batch, batch_idx=0, dataloader_idx=0):
        return self.eval_step(batch, batch_idx, dataloader_idx, "val")

    def _on_eval_epoch_end_semantic(self, log_prefix):
        miou_per_dataset = []
        iou_per_dataset_per_class = []
        for metric_idx, metric in enumerate(self.metrics):
            iou_per_dataset_per_class.append(metric.compute())
            metric.reset()

            for iou_idx, iou in enumerate(iou_per_dataset_per_class[-1]):
                self.log(
                    f"{log_prefix}_{metric_idx}_iou_{iou_idx}", iou, sync_dist=True
                )

            miou_per_dataset.append(float(iou_per_dataset_per_class[-1].mean()))
            self.log(
                f"{log_prefix}_{metric_idx}_miou", miou_per_dataset[-1], sync_dist=True
            )
            self._maybe_write_results_txt(
                metric_idx=metric_idx,
                per_class_iou=iou_per_dataset_per_class[-1],
                miou=miou_per_dataset[-1],
                log_prefix=log_prefix,
            )

    @staticmethod
    def _camel_to_snake(name: str) -> str:
        first_pass = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first_pass).lower()

    def _results_txt_path(self, metric_idx: int) -> str:
        datamodule = getattr(self.trainer, "datamodule", None)
        dataset_name = "dataset"
        root_dir = "."
        if datamodule is not None:
            dataset_name = self._camel_to_snake(type(datamodule).__name__)
            root_dir = getattr(datamodule, "root", ".")

        filename = self.results_txt_name.strip() if self.results_txt_name else ""
        if not filename:
            suffix = f"_dl{metric_idx}" if len(self.metrics) > 1 else ""
            filename = f"{dataset_name}{suffix}_results.txt"
        if not filename.endswith(".txt"):
            filename = f"{filename}.txt"

        out_dir = self.results_txt_dir.strip() if self.results_txt_dir else root_dir
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, filename)

    def _maybe_write_results_txt(
        self, metric_idx: int, per_class_iou: torch.Tensor, miou: float, log_prefix: str
    ) -> None:
        if not self.save_results_txt:
            return
        if not getattr(self.trainer, "is_global_zero", True):
            return

        results_path = self._results_txt_path(metric_idx)
        per_class = [float(v) for v in per_class_iou.detach().cpu().tolist()]
        ckpt_path = getattr(self.network, "ckpt_path", "")
        ckpt_prefix = getattr(self.network, "ckpt_prefix", "")
        backbone_impl = getattr(self.network, "backbone_impl", "")
        solo_method = getattr(self.network, "solo_method", "")
        solo_arch = getattr(self.network, "solo_arch", "")

        with open(results_path, "a", encoding="utf-8") as f:
            f.write(
                f"{log_prefix} "
                f"epoch={int(self.current_epoch)} "
                f"step={int(self.global_step)} "
                f"dataloader={metric_idx} "
                f"miou={float(miou):.6f}\n"
            )
            f.write("per_class_iou=" + ",".join(f"{v:.6f}" for v in per_class) + "\n")
            if ckpt_path:
                f.write(
                    "checkpoint="
                    f"{ckpt_path} prefix={ckpt_prefix} "
                    f"backbone_impl={backbone_impl} "
                    f"solo_method={solo_method} "
                    f"solo_arch={solo_arch}\n"
                )
            f.write("\n")

    def configure_optimizers(self):
        # two groups: head (lr) and encoder (lr * lr_multiplier_encoder)
        encoder_ids = {id(param) for param in self.network.encoder.parameters()}
        trainable = [param for param in self.parameters() if param.requires_grad]
        base_params = [param for param in trainable if id(param) not in encoder_ids]
        encoder_params = [param for param in trainable if id(param) in encoder_ids]
        self.print(
            f"[optimizer] encoder params={len(encoder_params)} other params={len(base_params)}"
        )

        return AdamW(
            [
                {"params": base_params, "lr": self.lr},
                {
                    "params": encoder_params,
                    "lr": self.lr * self.lr_multiplier_encoder,
                },
            ],
            weight_decay=self.weight_decay,
        )

    def scale_img_size_semantic(self, size: tuple[int, int]):
        factor = max(
            self.img_size[0] / size[0],
            self.img_size[1] / size[1],
        )

        return [round(s * factor) for s in size]

    def window_imgs_semantic(self, imgs):
        img_sizes = [img.shape[-2:] for img in imgs]

        crops, origins = [], []
        for i in range(len((imgs))):
            new_img = resize(
                imgs[i],
                self.scale_img_size_semantic(img_sizes[i]),
            )

            num_crops = math.ceil(max(new_img.shape[-2:]) / min(self.img_size))
            overlap = num_crops * min(self.img_size) - max(new_img.shape[-2:])
            overlap_per_crop = (overlap / (num_crops - 1)) if overlap > 0 else 0

            for j in range(num_crops):
                start = int(j * (min(self.img_size) - overlap_per_crop))
                end = start + min(self.img_size)
                crop = (
                    new_img[:, start:end, :]
                    if new_img.shape[-2] > new_img.shape[-1]
                    else new_img[:, :, start:end]
                )

                crops.append(crop)
                origins.append((i, start, end))

        return torch.stack(crops), origins, [img.shape[-2:] for img in imgs]

    def revert_window_logits_semantic(self, crop_logits, origins, img_sizes):
        logit_sums, logit_counts = [], []
        for size in img_sizes:
            h, w = self.scale_img_size_semantic(size)
            logit_sums.append(
                torch.zeros((crop_logits.shape[1], h, w), device=crop_logits.device)
            )
            logit_counts.append(
                torch.zeros((crop_logits.shape[1], h, w), device=crop_logits.device)
            )

        for crop_i, (img_i, start, end) in enumerate(origins):
            if img_sizes[img_i][0] > img_sizes[img_i][1]:
                logit_sums[img_i][:, start:end, :] += crop_logits[crop_i]
                logit_counts[img_i][:, start:end, :] += 1
            else:
                logit_sums[img_i][:, :, start:end] += crop_logits[crop_i]
                logit_counts[img_i][:, :, start:end] += 1

        return [
            interpolate((sums / counts)[None, ...], img_sizes[i], mode="bilinear")[0]
            for i, (sums, counts) in enumerate(zip(logit_sums, logit_counts))
        ]

    @staticmethod
    @torch.compiler.disable
    def to_per_pixel_targets_semantic(
        targets: list[dict],
        ignore_idx,
    ):
        per_pixel_targets = []
        for target in targets:
            per_pixel_target = torch.full(
                target["masks"].shape[-2:],
                ignore_idx,
                dtype=target["labels"].dtype,
                device=target["labels"].device,
            )

            for i, mask in enumerate(target["masks"]):
                per_pixel_target[mask] = target["labels"][i]

            per_pixel_targets.append(per_pixel_target)

        return per_pixel_targets
