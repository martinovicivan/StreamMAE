"""Sequential stream sampler (StreamMAE): consecutive frames, advancing by `delta` per step."""

from typing import Iterable, List

import torch.distributed as dist
from torch.utils.data import Sampler


class BlockDistributedBatchSlidingSampler(Sampler[List[int]]):
    """
    Sliding-window contiguous per-rank slices with stride `delta`.

    Rank r, step s:
        base = s * delta + r * per_device_bs
        batch = [base, ..., base + per_device_bs - 1]

    Only full batches are produced. World size / rank must not change after first use.
    """

    def __init__(
        self,
        dataset_len: int,
        per_device_batch_size: int,
        delta: int,  # stride between global steps
        start_step: int = 0,
    ):
        if per_device_batch_size <= 0:
            raise ValueError("per_device_batch_size must be > 0")
        if dataset_len < 0:
            raise ValueError("dataset_len must be >= 0")
        if delta <= 0:
            raise ValueError("delta must be > 0")
        if start_step < 0:
            raise ValueError("start_step must be >= 0")

        self.N = int(dataset_len)
        self.bs = int(per_device_batch_size)
        self.delta = int(delta)

        self._inited = False
        self.start_step = start_step

    def _lazy_init(self) -> None:
        if self._inited:
            return
        if dist.is_available() and dist.is_initialized():
            self._rank = dist.get_rank()
            self._world = dist.get_world_size()
        else:
            self._rank, self._world = 0, 1

        need = self._world * self.bs
        if self.N < need:
            total_steps = 0
        else:
            total_steps = (self.N - need) // self.delta + 1

        self._total_steps = total_steps

        self._inited = True

    def __iter__(self) -> Iterable[List[int]]:
        self._lazy_init()
        for s in range(self.start_step, self._total_steps):
            base = s * self.delta + self._rank * self.bs
            yield list(range(base, base + self.bs))

    def __len__(self) -> int:
        # number of batches of the whole run (also after a resume)
        self._lazy_init()
        return self._total_steps
