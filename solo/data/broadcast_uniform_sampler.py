"""IID sampler (MAE IID baseline): every batch drawn uniformly from all frames."""

from typing import Iterator, List

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class BroadcastUniformBatchSampler(Sampler[List[int]]):
    """Uniform random batch sampler synced across DDP ranks via broadcast."""

    def __init__(
        self,
        dataset_len: int,
        per_device_batch_size: int,
        seed: int = 0,
        num_batches: int = 0,
        start_step: int = 0,
    ):
        if dataset_len <= 0:
            raise ValueError("dataset_len must be > 0")
        if per_device_batch_size <= 0:
            raise ValueError("per_device_batch_size must be > 0")
        if num_batches <= 0:
            raise ValueError("num_batches must be > 0 when using broadcast sampler.")

        self.dataset_len = dataset_len
        self.per_device_batch_size = per_device_batch_size
        self.seed = seed
        self.num_batches = num_batches
        # resume: batch s is always drawn with seed + s, so skipping the first
        # start_step batches continues the uninterrupted sequence exactly
        assert start_step >= 0
        self.start_step = int(start_step)

        self._inited = False

    def _lazy_init(self) -> None:
        if self._inited:
            return
        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        else:
            self.rank = 0
            self.world_size = 1

        self.global_batch_size = self.per_device_batch_size * self.world_size
        if self.dataset_len < self.global_batch_size:
            raise ValueError(
                "dataset_len must be >= global_batch_size for non-replacement sampling."
            )

        self._inited = True

    def __len__(self) -> int:
        # number of batches of the whole run (also after a resume)
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        self._lazy_init()
        for step in range(self.start_step, self.num_batches):
            backend = (
                dist.get_backend()
                if dist.is_available() and dist.is_initialized()
                else None
            )
            # with NCCL the indices are drawn on the GPU, so a single-process (CPU)
            # run draws a different sequence
            use_cuda = backend == "nccl"
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if use_cuda
                else torch.device("cpu")
            )
            generator = torch.Generator(device=device)

            if self.rank == 0:
                generator.manual_seed(self.seed + step)
                idxs = torch.randperm(
                    self.dataset_len, generator=generator, device=device
                )[: self.global_batch_size]
            else:
                idxs = torch.empty(
                    self.global_batch_size, dtype=torch.long, device=device
                )

            if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                dist.broadcast(idxs, src=0)

            start = self.rank * self.per_device_batch_size
            end = start + self.per_device_batch_size
            yield idxs[start:end].tolist()
