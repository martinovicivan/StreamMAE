# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in eval/depth/LICENSE (Pixio, FAIR Noncommercial Research License).
# --------------------------------------------------------
# References:
# DINO: https://github.com/facebookresearch/dino
# distributed setup: https://github.com/BIGBALLON/distribuuuu
# --------------------------------------------------------
# Modified for StreamMAE: solo-learn checkpoint loading, torchrun-only distributed setup.

from collections import defaultdict, deque
import datetime
import os
import time

import torch
import torch.distributed as dist

HEAD_KEYS = ('head.weight', 'head.bias')


def load_pretrained_ckp(model, pretrained_ckp, method, ckpt_prefix='backbone'):
    """Strictly load encoder weights into ``model.vit`` (an ``MAEViTAdapter``).

    Accepted: a solo-learn Lightning ``.ckpt`` (``{"state_dict": {"backbone.<key>": ...}}``),
    a plain dict ``{"backbone.<key>": tensor}``, or an encoder exported by
    scripts/export_timm.py (``model.safetensors``), see
    ``solo.backbones.vit.load_encoder_state_dict``. ``ckpt_prefix`` selects the namespace
    of ``.ckpt`` files (``backbone``, ``momentum_backbone`` for the DINO / MoCo-v3 teacher).
    ``''`` uses the keys as they are. ``head.weight`` / ``head.bias`` are ignored.
    Raises if the checkpoint was pretrained with another method than ``method``.
    """
    if not pretrained_ckp:
        raise ValueError('a pretrained checkpoint is required (--pretrained_ckp)')
    from solo.backbones.vit import load_encoder_state_dict  # path set up by encoders.build_encoder
    state_dict = load_encoder_state_dict(pretrained_ckp, method, ckpt_prefix)
    target = model.vit
    for key in HEAD_KEYS:  # keep the model's own (unused) classifier head
        state_dict.pop(key, None)
        if key in target.state_dict():
            state_dict[key] = target.state_dict()[key]
    target.load_state_dict(state_dict, strict=True)
    print(f"[load_pretrained_ckp] loaded '{pretrained_ckp}' with strict=True (ignored head.weight/head.bias)")


def setup_distributed(backend='nccl', port=None):
    """Initialise the process group from the torchrun environment."""
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', str(port or 29500))
    os.environ['LOCAL_RANK'] = str(local_rank)
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, world_size=world_size, rank=rank,
                                device_id=torch.device("cuda", local_rank))
    return rank, world_size


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = '{median:.6f} ({global_avg:.6f})'
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """Warning: does not synchronize the deque!"""
        if not (dist.is_available() and dist.is_initialized()):
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        return torch.tensor(list(self.deque)).median().item()

    @property
    def avg(self):
        return torch.tensor(list(self.deque), dtype=torch.float32).mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median, avg=self.avg, global_avg=self.global_avg, max=self.max, value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter='\t'):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")

    def __str__(self):
        return self.delimiter.join(f'{name}: {meter}' for name, meter in self.meters.items())

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=''):
        start_time = end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = self.delimiter.join([
            '[{current_time}]', header, '[{0' + space_fmt + '}/{1}]', 'eta: {eta}', '{meters}',
            'time: {time}', 'data: {data}', 'max mem: {memory:.0f}',
        ])
        for i, obj in enumerate(iterable):
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if (i % print_freq == 0 or i == len(iterable) - 1) and dist.get_rank() == 0:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                print(log_msg.format(
                    i, len(iterable),
                    current_time=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    eta=str(datetime.timedelta(seconds=int(eta_seconds))),
                    meters=str(self), time=str(iter_time), data=str(data_time),
                    memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0))
            end = time.time()
        total_time = time.time() - start_time
        if dist.get_rank() == 0:
            print('[{}]  {}  Total time: {} ({:.4f} s / it)'.format(
                datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), header,
                str(datetime.timedelta(seconds=int(total_time))), total_time / len(iterable)))
