# Derived from benchmark-vfm-ss (https://github.com/tue-mps/benchmark-vfm-ss)
# Copyright (c) 2024 Mobile Perception Systems Lab at TU/e. MIT License (see LICENSE).
# Modified for StreamMAE: the UrbanScenes base class is merged into Cityscapes.

from pathlib import Path
from typing import Union
from torch.utils.data import DataLoader

from datasets.lightning_data_module import LightningDataModule
from datasets.mappings import get_cityscapes_mapping
from datasets.dataset import Dataset
from datasets.transforms import Transforms


class Cityscapes(LightningDataModule):
    def __init__(
        self,
        root,
        devices,
        num_workers: int,
        img_size: tuple[int, int] = (1024, 1024),
        batch_size: int = 1,
        num_classes: int = 19,
        num_metrics: int = 1,
        ignore_idx: int = 255,
    ) -> None:
        super().__init__(
            root=root,
            devices=devices,
            batch_size=batch_size,
            num_workers=num_workers,
            num_classes=num_classes,
            num_metrics=num_metrics,
            ignore_idx=ignore_idx,
            img_size=img_size,
        )

        self.transforms = Transforms(self.img_size, (0.5, 2.0))

        self.save_hyperparameters()

    def setup(self, stage: Union[str, None] = None) -> LightningDataModule:
        cityscapes_dataset_kwargs = {
            "img_suffix": ".png",
            "target_suffix": ".png",
            "img_stem_suffix": "leftImg8bit",
            "target_stem_suffix": "gtFine_labelIds",
            "zip_path": Path(self.root, "leftImg8bit_trainvaltest.zip"),
            "target_zip_path": Path(self.root, "gtFine_trainvaltest.zip"),
            "class_mapping": get_cityscapes_mapping(),
        }
        self.cityscapes_train_dataset = Dataset(
            transforms=self.transforms,
            img_folder_path_in_zip=Path("./leftImg8bit/train"),
            target_folder_path_in_zip=Path("./gtFine/train"),
            ignore_idx=self.ignore_idx,
            **cityscapes_dataset_kwargs,
        )
        self.cityscapes_val_dataset = Dataset(
            img_folder_path_in_zip=Path("./leftImg8bit/val"),
            target_folder_path_in_zip=Path("./gtFine/val"),
            ignore_idx=self.ignore_idx,
            **cityscapes_dataset_kwargs,
        )

        return self

    def train_dataloader(self):
        return DataLoader(
            self.cityscapes_train_dataset,
            shuffle=True,
            drop_last=True,
            collate_fn=self.train_collate,
            **self.dataloader_kwargs,
        )

    def val_dataloader(self):
        return DataLoader(
            self.cityscapes_val_dataset,
            collate_fn=self.eval_collate,
            **self.dataloader_kwargs,
        )
