"""DataDrop (StreamMAE): batches drawn from a sliding window over the frame stream.

The stream advances by `delta` frames per step into a window of the last
`window` frames (2048 in the paper). Every step trains on a batch drawn
uniformly from that window (512 of the 2048 frames) and the other frames are
skipped for that step.

On resume the window is refilled from the resumed stream position.
"""

import math
from collections import deque
from typing import Iterable, List, Optional

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class DataDrop(Sampler[List[int]]):
    """Sliding window over the frame stream. Every batch is sampled from it.

    At every global step rank 0 appends the next ``delta`` stream indices to a
    window of the last ``window`` frames, samples a global batch uniformly from
    the window (without replacement) and broadcasts it to all ranks. Each rank
    yields its own contiguous slice of the global batch.

    The first ``ceil(min_fill / delta) - 1`` steps only fill the window.

    ``require_prev_in_window`` drops the oldest index of the window from the
    candidates, so every sampled frame has its predecessor in the window (used
    when the dataset reads the previous frame for motion scoring).
    """

    def __init__(
        self,
        dataset_len: int,
        per_device_batch_size: int,
        window: int,
        delta: int,
        start_step: int = 0,
        min_fill: Optional[int] = None,
        seed: int = 0,
        require_prev_in_window: bool = False,
    ):
        if per_device_batch_size <= 0:
            raise ValueError("per_device_batch_size must be > 0")
        if dataset_len < 0:
            raise ValueError("dataset_len must be >= 0")
        if window <= 0:
            raise ValueError("window must be > 0")
        if delta <= 0:
            raise ValueError("delta must be > 0")
        if start_step < 0:
            raise ValueError("start_step must be >= 0")

        self.N = int(dataset_len)
        self.bs = int(per_device_batch_size)
        self.window = int(window)
        self.delta = int(delta)
        self.start_step = int(start_step)
        self.min_fill = int(min_fill) if min_fill is not None else None
        self.seed = int(seed)
        self.require_prev_in_window = bool(require_prev_in_window)

        self._inited = False
        self._total_steps = 0
        self._rank = 0
        self._world = 1
        self._global_bs = 0
        self._window = None
        self._warmup_steps = 0

    def _lazy_init(self) -> None:
        if self._inited:
            return
        if dist.is_available() and dist.is_initialized():
            self._rank = dist.get_rank()
            self._world = dist.get_world_size()
        else:
            self._rank, self._world = 0, 1

        self._global_bs = self._world * self.bs
        if self.window < self._global_bs:
            raise ValueError(
                f"window ({self.window}) must be >= global_batch_size ({self._global_bs})"
            )
        if self.min_fill is None:
            self.min_fill = self.window
        if self.min_fill < self._global_bs:
            raise ValueError(
                f"min_fill ({self.min_fill}) must be >= global_batch_size ({self._global_bs})"
            )
        if self.min_fill > self.window:
            raise ValueError(
                f"min_fill ({self.min_fill}) must be <= window ({self.window})"
            )
        if self.start_step > 0 and self.min_fill != self.window:
            # the window is refilled with min_fill frames after a resume
            raise ValueError("resuming DataDrop is exact only with min_fill == window")
        if self.require_prev_in_window and self.min_fill <= self._global_bs:
            raise ValueError(
                "When require_prev_in_window=True, min_fill must be > global_batch_size "
                f"(got min_fill={self.min_fill}, global_batch_size={self._global_bs})."
            )

        if self.N < self.delta:
            total_steps = 0
        else:
            total_steps = (self.N - self.delta) // self.delta + 1
        self._total_steps = total_steps

        if self.min_fill <= self.delta:
            self._warmup_steps = 0
        else:
            self._warmup_steps = max(
                0, math.ceil(self.min_fill / self.delta) - 1
            )
        self._window = deque(maxlen=self.window)
        self._inited = True

    def _candidate_indices(self, buf_list: List[int]) -> List[int]:
        candidate_list = list(dict.fromkeys(buf_list))
        if self.require_prev_in_window:
            # Window indices are sequential, so only the oldest one may lack its
            # predecessor inside the window.
            candidate_list = candidate_list[1:]
        return candidate_list

    def __iter__(self) -> Iterable[List[int]]:
        self._lazy_init()
        distributed = dist.is_available() and dist.is_initialized()
        # NCCL broadcasts need CUDA tensors
        device = "cuda" if distributed and dist.get_backend() == "nccl" else "cpu"
        first_sample_step = self.start_step + self._warmup_steps
        for s in range(self.start_step, self._total_steps):
            # rank 0 holds the window and appends the next `delta` stream frames
            if self._rank == 0:
                base = s * self.delta
                self._window.extend(range(base, base + self.delta))
            if s < first_sample_step:
                continue

            if self._rank == 0:
                candidate_list = self._candidate_indices(list(self._window))
                if len(candidate_list) < self._global_bs:  # excluded by the checks in _lazy_init
                    raise RuntimeError(
                        f"DataDrop window holds {len(candidate_list)} candidates at step {s}, "
                        f"fewer than the global batch size {self._global_bs}"
                    )
                buf_tensor = torch.tensor(candidate_list, dtype=torch.long)
                g = torch.Generator(device="cpu")
                g.manual_seed(self.seed + s)
                perm = torch.randperm(buf_tensor.numel(), generator=g)
                sampled = buf_tensor.index_select(0, perm[: self._global_bs]).to(device)
            else:
                sampled = torch.empty((self._global_bs,), dtype=torch.long, device=device)

            if distributed:
                dist.broadcast(sampled, src=0)

            start = self._rank * self.bs
            yield sampled[start : start + self.bs].tolist()

    def __len__(self) -> int:
        # number of batches of the whole run (Lightning's progress after a resume
        # continues from the restored step)
        self._lazy_init()
        return max(0, self._total_steps - self._warmup_steps)
