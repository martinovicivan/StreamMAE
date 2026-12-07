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
# Modified for StreamMAE: video-frame dataset and stream samplers instead of image datasets.

import random
from typing import Callable, List, Optional, Sequence, Type

import torch
from PIL import Image, ImageFilter, ImageOps
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from torchvision import transforms

from .broadcast_uniform_sampler import BroadcastUniformBatchSampler
from .datadrop import DataDrop
from .sliding_block_sampler import BlockDistributedBatchSlidingSampler
from .videoframe_dataset import VideoFrameStepDataset


def dataset_with_index(DatasetClass: Type[Dataset]) -> Type[Dataset]:
    """Factory for datasets that also returns the data index.

    Args:
        DatasetClass (Type[Dataset]): Dataset class to be wrapped.

    Returns:
        Type[Dataset]: dataset with index.
    """

    class DatasetWithIndex(DatasetClass):
        def __getitem__(self, index):
            data = super().__getitem__(index)
            return (index, *data)

    return DatasetWithIndex


class GaussianBlur:
    def __init__(self, sigma: Sequence[float] = None):
        """Gaussian blur as a callable object.

        Args:
            sigma (Sequence[float]): range to sample the radius of the gaussian blur filter.
                Defaults to [0.1, 2.0].
        """

        if sigma is None:
            sigma = [0.1, 2.0]

        self.sigma = sigma

    def __call__(self, img: Image) -> Image:
        """Applies gaussian blur to an input image.

        Args:
            img (Image): an image in the PIL.Image format.

        Returns:
            Image: blurred image.
        """

        sigma = random.uniform(self.sigma[0], self.sigma[1])
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
        return img


class Solarization:
    """Solarization as a callable object."""

    def __call__(self, img: Image) -> Image:
        """Applies solarization to an input image.

        Args:
            img (Image): an image in the PIL.Image format.

        Returns:
            Image: solarized image.
        """

        return ImageOps.solarize(img)


class Equalization:
    def __call__(self, img: Image) -> Image:
        return ImageOps.equalize(img)


class NCropAugmentation:
    def __init__(self, transform: Callable, num_crops: int):
        """Creates a pipeline that apply a transformation pipeline multiple times.

        Args:
            transform (Callable): transformation pipeline.
            num_crops (int): number of crops to create from the transformation pipeline.
        """

        self.transform = transform
        self.num_crops = num_crops

    def __call__(self, x: Image) -> List[torch.Tensor]:
        """Applies transforms n times to generate n crops.

        Args:
            x (Image): an image in the PIL.Image format.

        Returns:
            List[torch.Tensor]: the n crops in the tensor format.
        """

        return [self.transform(x) for _ in range(self.num_crops)]

    def __repr__(self) -> str:
        return f"{self.num_crops} x [{self.transform}]"


class FullTransformPipeline:
    def __init__(self, transforms: Callable) -> None:
        self.transforms = transforms

    def __call__(self, x: Image) -> List[torch.Tensor]:
        """Applies every NCropAugmentation and concatenates their crops.

        Args:
            x (Image): an image in the PIL.Image format.

        Returns:
            List[torch.Tensor]: all crops in the tensor format.
        """

        out = []
        for transform in self.transforms:
            out.extend(transform(x))
        return out

    def __repr__(self) -> str:
        return "\n".join(str(transform) for transform in self.transforms)


def build_transform_pipeline(cfg):
    """Creates a pipeline of transformations from an augmentation config node.
    The node needs to be in the following format:
        crop_size: int
        [OPTIONAL] mean: float (default: ImageNet mean)
        [OPTIONAL] std: float (default: ImageNet std)
        rrc:
            enabled: bool
            crop_min_scale: float
            crop_max_scale: float
        color_jitter:
            prob: float
            brightness: float
            contrast: float
            saturation: float
            hue: float
        grayscale:
            prob: float
        gaussian_blur:
            prob: float
        solarization:
            prob: float
        equalization:
            prob: float
        horizontal_flip:
            prob: float
    """

    mean = cfg.get("mean", IMAGENET_DEFAULT_MEAN)
    std = cfg.get("std", IMAGENET_DEFAULT_STD)

    augmentations = []
    if cfg.rrc.enabled:
        augmentations.append(
            transforms.RandomResizedCrop(
                cfg.crop_size,
                scale=(cfg.rrc.crop_min_scale, cfg.rrc.crop_max_scale),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
        )
    else:
        augmentations.append(
            transforms.Resize(
                cfg.crop_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
        )

    if cfg.color_jitter.prob:
        augmentations.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        cfg.color_jitter.brightness,
                        cfg.color_jitter.contrast,
                        cfg.color_jitter.saturation,
                        cfg.color_jitter.hue,
                    )
                ],
                p=cfg.color_jitter.prob,
            ),
        )

    if cfg.grayscale.prob:
        augmentations.append(transforms.RandomGrayscale(p=cfg.grayscale.prob))

    if cfg.gaussian_blur.prob:
        augmentations.append(
            transforms.RandomApply([GaussianBlur()], p=cfg.gaussian_blur.prob)
        )

    if cfg.solarization.prob:
        augmentations.append(
            transforms.RandomApply([Solarization()], p=cfg.solarization.prob)
        )

    if cfg.equalization.prob:
        augmentations.append(
            transforms.RandomApply([Equalization()], p=cfg.equalization.prob)
        )

    if cfg.horizontal_flip.prob:
        augmentations.append(
            transforms.RandomHorizontalFlip(p=cfg.horizontal_flip.prob)
        )

    augmentations.append(transforms.ToTensor())
    augmentations.append(transforms.Normalize(mean=mean, std=std))

    augmentations = transforms.Compose(augmentations)
    return augmentations


def prepare_videoframe_dataset(
    train_data_path: str,
    transform: Callable,
    step: int,
    batch_size: int,
    **videoframe_kwargs,
) -> Dataset:
    """Video-frame stream (see solo.data.videoframe_dataset) that also returns the index."""

    return dataset_with_index(VideoFrameStepDataset)(
        train_data_path,
        step=step,
        transform=transform,
        batch_size=batch_size,
        **videoframe_kwargs,
    )


SAMPLERS = ("datadrop", "stream", "iid")


def prepare_dataloader(
    train_dataset: Dataset,
    sampler: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    delta: Optional[int] = None,
    start_step: int = 0,
    datadrop_window: int = 0,
    datadrop_min_fill: int = 0,
    datadrop_require_prev_in_window: bool = False,
    iid_num_batches: int = 0,
) -> DataLoader:
    """Training dataloader. Every sampler shards the global batch across ranks itself.

    * ``datadrop``: the stream advances by ``delta`` frames per step into a window of
      ``datadrop_window`` frames, and every batch is drawn uniformly from the window.
    * ``stream``: sequential stream without window. Every rank reads a contiguous
      slice and the stream advances by ``delta`` frames per step.
    * ``iid``: ``iid_num_batches`` batches drawn uniformly from the whole stream.

    ``start_step`` (resume) skips the batches of the first ``start_step`` steps.
    """

    n = len(train_dataset)
    if sampler == "datadrop":
        assert delta is not None and delta > 0, "datadrop needs data.sliding_delta > 0"
        assert datadrop_window > 0, "datadrop needs data.datadrop_window > 0"
        batch_sampler = DataDrop(
            dataset_len=n,
            per_device_batch_size=batch_size,
            window=datadrop_window,
            delta=delta,
            start_step=start_step,
            min_fill=datadrop_min_fill if datadrop_min_fill > 0 else None,
            seed=seed,
            require_prev_in_window=datadrop_require_prev_in_window,
        )
        desc = f"DataDrop (window={datadrop_window}, delta={delta})"
    elif sampler == "stream":
        assert delta is not None and delta > 0, "the stream sampler needs data.sliding_delta > 0"
        batch_sampler = BlockDistributedBatchSlidingSampler(
            dataset_len=n, per_device_batch_size=batch_size, delta=delta, start_step=start_step
        )
        desc = f"sequential stream (delta={delta})"
    elif sampler == "iid":
        assert iid_num_batches > 0, "the IID sampler needs data.uniform_ddp_num_batches > 0"
        batch_sampler = BroadcastUniformBatchSampler(
            dataset_len=n,
            per_device_batch_size=batch_size,
            seed=seed,
            num_batches=iid_num_batches,
            start_step=start_step,
        )
        desc = f"IID uniform ({iid_num_batches} batches)"
    else:
        raise ValueError(f"Unknown sampler {sampler!r}, expected one of {SAMPLERS}")
    print(f"Sampler: {desc}, {n} frames, {batch_size} per device")

    return DataLoader(
        train_dataset,
        num_workers=num_workers,
        pin_memory=True,
        batch_sampler=batch_sampler,
    )
