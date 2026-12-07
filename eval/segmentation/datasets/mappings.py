# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: ADE20K and Cityscapes mappings only.

import torchvision


def get_cityscapes_mapping():
    return {
        class_.id: class_.train_id
        for class_ in torchvision.datasets.Cityscapes.classes
    }


def get_ade20k_mapping():
    return {i: i - 1 for i in range(1, 151)}
