# Evaluation

| Task | Datasets | Launcher | Code |
|---|---|---|---|
| Semantic segmentation | ADE20K, Cityscapes | `scripts/eval_segmentation.sh` | `eval/segmentation/` (from [benchmark-vfm-ss](https://github.com/tue-mps/benchmark-vfm-ss)) |
| Monocular depth | NYUv2, KITTI | `scripts/eval_depth.sh` | `eval/depth/` (from [Pixio](https://github.com/facebookresearch/pixio)) |

Both run on one GPU with the paper settings by default. Set `IMAGE=streammae.sif` to run
inside the Apptainer image. All options are listed in the header of each launcher.

For ImageNet-1K fine-tuning we used the code of the original
[MAE](https://github.com/facebookresearch/mae/blob/main/FINETUNE.md), with the settings in
Appendix F.1.

## Checkpoints

`CKPT` is a released `model.safetensors` or a `.ckpt` written by `main_pretrain.py`. From a
`.ckpt` we evaluate the encoder for MAE and the teacher for DINO and MoCo-v3
(`CKPT_PREFIX` selects another one).

`METHOD` (`mae`, `mocov3` or `dino`) must be the pretraining method, because it picks the
ViT: the ViT-S has 12 heads for MAE and MoCo-v3, and 6 for DINO. The launchers check it
against the checkpoint.

## Semantic segmentation

Put the official zips, unextracted, into one folder per dataset (`DATA_ROOT`):

```text
ade20k/ADEChallengeData2016.zip
cityscapes/leftImg8bit_trainvaltest.zip
cityscapes/gtFine_trainvaltest.zip
```

```bash
CKPT=/models/model.safetensors METHOD=mae ARCH=vit_small \
DATASET=ade20k DATA_ROOT=/data/ade20k OUTPUT_DIR=/results/ade20k \
bash scripts/eval_segmentation.sh
```

Results go to `OUTPUT_DIR/<dataset>_results.txt`, one block per validation (every 1000
steps). The last block is the final result. The first one (`step=0`) is only Lightning's
sanity check. `miou` is a fraction (0.638 is 63.8 mIoU). `USE_WANDB=1` also logs to W&B.

## Depth

We use the NYUv2 and KITTI (Eigen split) layouts of
[BTS](https://github.com/cleinc/bts), as tars or extracted folders. The split files are in
`eval/depth/monodepth/splits/`. Pixio's README explains
[how to prepare both datasets](https://github.com/facebookresearch/pixio#monocular-depth-estimation)
in this layout.

```text
nyu_depth_v2/sync/<scene>/rgb_*.jpg, sync_depth_*.png                       # train
nyu_depth_v2/official_splits/test/<scene_type>/rgb_*.jpg, sync_depth_*.png  # test
kitti/images/<date>/<drive>_sync/image_02/data/*.png
kitti/annotations/<drive>_sync/proj_depth/groundtruth/image_02/*.png
```

```bash
CKPT=/models/model.safetensors METHOD=mae ARCH=vit_small \
DATASET=nyuv2 NYUV2_TAR=/data/nyu_depth_v2.tar OUTPUT_DIR=/results/nyuv2 \
bash scripts/eval_depth.sh
# KITTI: DATASET=kitti KITTI_TAR=/data/kitti.tar (or DATA_ROOT=<extracted folder>)
```

`OUTPUT_DIR` gets `*_metrics.csv` (one row per epoch), `*_results.json` and `*_last.pth`
(the model after the last epoch, 0.6 GB for ViT-S and 1.4 GB for ViT-B). The json has the
metrics after the last epoch under `last` and the best epoch of each metric under `best`.
The paper reports `last`, as mean ± std over `SEED=0` and `SEED=1`. To reproduce the
paper's ViT-S MAE numbers (6 heads, see the
[model zoo](MODEL_ZOO.md#head-count-mismatch-in-our-depth-evaluation)), add
`ENCODER_IMPL=legacy`.

## Licenses

`eval/segmentation/` is MIT licensed. `eval/depth/` is under the FAIR Noncommercial
Research License and may only be used for noncommercial research. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
