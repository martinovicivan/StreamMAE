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
# Modified for StreamMAE: offline ImageNet-100 kNN probe during training.
#
# Every `every_n_steps` optimizer steps and at the end of training, each encoder of the
# method (`backbone`, `momentum_backbone`, `swa_backbone`, if present) embeds the bank
# and val images. The weighted kNN accuracy is logged as knn_acc{1,5}_full{,_teacher,_swa}.

from typing import List

import torch
from lightning.pytorch.callbacks import Callback
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from solo.data.classification_dataloader import prepare_knn_datasets

# (LightningModule attribute, metric-name suffix) of the encoders that are probed
_ENCODERS = (("backbone", ""), ("momentum_backbone", "_teacher"), ("swa_backbone", "_swa"))


class _KNNBank:
    """Features / labels of the bank (train) and query (val) images, kept on rank 0."""

    def __init__(self, k: int, distance: str, T: float = 0.07, epsilon: float = 1e-5,
                 max_distance_matrix_size: int = int(5e6)):
        assert distance in ("euclidean", "cosine"), f"unknown kNN distance {distance!r}"
        self.k, self.distance, self.T, self.epsilon = k, distance, T, epsilon
        self.max_distance_matrix_size = max_distance_matrix_size
        self.reset()

    def reset(self):
        self.features = {"train": [], "val": []}
        self.targets = {"train": [], "val": []}

    def add(self, split: str, features: torch.Tensor, targets: torch.Tensor):
        self.features[split].append(features)
        self.targets[split].append(targets)

    @torch.no_grad()
    def accuracy(self):
        """Weighted kNN top-1 / top-5 (%), as in solo-learn's WeightedKNNClassifier:
        1/(d + eps) weights for euclidean, exp(sim/T) for cosine. Chunked distance matrix."""
        assert self.features["train"] and self.features["val"], "empty kNN bank"
        train_features = torch.cat(self.features["train"])
        train_targets = torch.cat(self.targets["train"])
        test_features = torch.cat(self.features["val"])
        test_targets = torch.cat(self.targets["val"])

        if self.distance == "cosine":
            train_features = torch.nn.functional.normalize(train_features)
            test_features = torch.nn.functional.normalize(test_features)

        num_classes = int(torch.max(train_targets.max(), test_targets.max()).item()) + 1
        num_train_images = train_targets.size(0)
        num_test_images = test_targets.size(0)
        chunk_size = min(max(1, self.max_distance_matrix_size // num_train_images), num_test_images)
        k = min(self.k, num_train_images)

        top1, top5, total = 0.0, 0.0, 0
        retrieval_one_hot = torch.zeros(k, num_classes, device=train_features.device)
        for idx in range(0, num_test_images, chunk_size):
            features = test_features[idx : min((idx + chunk_size), num_test_images), :]
            targets = test_targets[idx : min((idx + chunk_size), num_test_images)]
            batch_size = targets.size(0)

            if self.distance == "cosine":
                similarities = torch.mm(features, train_features.t())
            else:
                similarities = 1 / (torch.cdist(features, train_features) + self.epsilon)

            similarities, indices = similarities.topk(k, largest=True, sorted=True)
            candidates = train_targets.view(1, -1).expand(batch_size, -1)
            retrieved_neighbors = torch.gather(candidates, 1, indices)

            retrieval_one_hot.resize_(batch_size * k, num_classes).zero_()
            retrieval_one_hot.scatter_(1, retrieved_neighbors.view(-1, 1), 1)

            if self.distance == "cosine":
                similarities = similarities.clone().div_(self.T).exp_()

            probs = torch.sum(
                torch.mul(
                    retrieval_one_hot.view(batch_size, -1, num_classes),
                    similarities.view(batch_size, -1, 1),
                ),
                1,
            )
            _, predictions = probs.sort(1, True)

            correct = predictions.eq(targets.data.view(-1, 1))
            top1 = top1 + correct.narrow(1, 0, 1).sum().item()
            top5 = top5 + correct.narrow(1, 0, min(5, k, correct.size(-1))).sum().item()
            total += targets.size(0)

        self.reset()
        return top1 * 100.0 / total, top5 * 100.0 / total


def _log_knn_metrics(trainer, pl_module, acc1: float, acc5: float, suffix: str = ""):
    name_acc1 = f"knn_acc1_full{suffix}"
    name_acc5 = f"knn_acc5_full{suffix}"
    # Avoid Lightning's cached-metrics re-logging by writing directly to the logger.
    pl_module.log(name_acc1, acc1, prog_bar=True, logger=False, rank_zero_only=True)
    pl_module.log(name_acc5, acc5, prog_bar=True, logger=False, rank_zero_only=True)
    if trainer.logger is not None:
        trainer.logger.log_metrics({name_acc1: acc1, name_acc5: acc5}, step=trainer.global_step)


def _build_knn_loaders(trainer, train_dir: str, val_dir: str, batch_size: int, num_workers: int,
                       image_size: int):
    """Builds the bank (train) and val loaders with DistributedSamplers."""
    tr_ds, val_ds = prepare_knn_datasets(train_dir, val_dir, image_size=image_size)
    loaders = []
    for ds, shuffle in ((tr_ds, True), (val_ds, False)):
        sampler = DistributedSampler(
            ds, num_replicas=trainer.world_size, rank=trainer.global_rank, shuffle=shuffle
        )
        loaders.append(
            DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
        )
    return loaders


def _fill_knn(bank: _KNNBank, loader, trainer, pl_module, backbone, split: str, desc: str):
    """Extracts backbone(x) features on every rank, all-gathers them and appends
    them to the rank-0 bank."""
    it = tqdm(loader, desc=desc, leave=False) if trainer.global_rank == 0 else loader
    for x, y in it:
        x, y = x.to(pl_module.device), y.to(pl_module.device)
        feats = backbone(x)
        feats_all = pl_module.all_gather(feats).view(-1, feats.size(-1))
        y_all = pl_module.all_gather(y).view(-1)
        if trainer.global_rank == 0:
            bank.add(split, feats_all.detach(), y_all.detach())


class OfflineKNN(Callback):
    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        k: int = 20,
        every_n_steps: int = 5000,
        batch_size: int = 256,
        num_workers: int = 8,
        distance: str = "euclidean",
        image_size: int = 224,
    ):
        super().__init__()
        assert every_n_steps > 0, "offline_knn.every_n_steps must be > 0"
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.every_n_steps = every_n_steps
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.bank = _KNNBank(k, distance)
        self._prepared = False
        self._last_eval_step = -1

    def setup(self, trainer, pl_module, stage=None):
        if self._prepared:
            return
        self.train_loader, self.val_loader = _build_knn_loaders(
            trainer, self.train_dir, self.val_dir, self.batch_size, self.num_workers, self.image_size
        )
        self._prepared = True

    def _evaluate(self, trainer, pl_module, tag: str):
        modes = (pl_module.backbone.training, getattr(pl_module, "momentum_backbone", pl_module.backbone).training)
        for attr, suffix in _ENCODERS:
            backbone = getattr(pl_module, attr, None)
            if backbone is None:
                continue
            backbone.eval()
            self.bank.reset()
            _fill_knn(self.bank, self.train_loader, trainer, pl_module, backbone,
                      "train", f"{tag} kNN (train bank{suffix})")
            _fill_knn(self.bank, self.val_loader, trainer, pl_module, backbone,
                      "val", f"{tag} kNN (val{suffix})")
            if trainer.global_rank == 0:
                _log_knn_metrics(trainer, pl_module, *self.bank.accuracy(), suffix)

        trainer.strategy.barrier()
        # restore the train mode of student / teacher (an SWA copy stays in eval mode)
        if modes[0]:
            pl_module.backbone.train()
        if modes[1] and hasattr(pl_module, "momentum_backbone"):
            pl_module.momentum_backbone.train()

    @torch.no_grad()
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step == self._last_eval_step or step % self.every_n_steps != 0:
            return
        # deterministic DistributedSampler shards per trigger
        self.train_loader.sampler.set_epoch(step)
        self.val_loader.sampler.set_epoch(step)
        self._evaluate(trainer, pl_module, f"[Step {step}]")
        self._last_eval_step = step

    @torch.no_grad()
    def on_train_epoch_end(self, trainer, pl_module):
        # samplers keep the epoch of the last step trigger
        self._evaluate(trainer, pl_module, f"[Epoch {trainer.current_epoch}]")


def configure_offline_knn(cfg: DictConfig, callbacks: List[Callback]) -> None:
    """Appends the offline kNN probe to `callbacks` if offline_knn.enabled."""
    if not cfg.offline_knn.enabled:
        return
    knn_cfg = cfg.offline_knn
    print(f"kNN probe: {knn_cfg.bank_dir} (k={knn_cfg.k}) every {knn_cfg.every_n_steps} steps")
    callbacks.append(
        OfflineKNN(
            train_dir=knn_cfg.bank_dir,
            val_dir=knn_cfg.val_dir,
            k=knn_cfg.k,
            every_n_steps=knn_cfg.every_n_steps,
            batch_size=knn_cfg.batch_size,
            num_workers=knn_cfg.num_workers,
            distance=knn_cfg.distance,
            image_size=knn_cfg.image_size,
        )
    )
