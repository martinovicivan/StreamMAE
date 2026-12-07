<div align="center">

# StreamMAE

### I Have a Stream:<br>Making Self-Supervised Learning Work on Continuous Video

**Ivan Martinović** &nbsp;&middot;&nbsp; **Lukas Knobel** &nbsp;&middot;&nbsp; **Yuki M. Asano**

**NeurIPS 2026**

<br>

[![arXiv](https://img.shields.io/badge/arXiv-2609.40333-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.40333)
[![Project page](https://img.shields.io/badge/Project%20page-StreamMAE-0a7ea4)](https://martinovicivan.github.io/StreamMAE)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-StreamMAE-ffd21e)](https://huggingface.co/collections/FunAILab/streammae)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-WalkingToursPP-ffd21e)](https://huggingface.co/datasets/FunAILab/WalkingToursPP)
[![License](https://img.shields.io/badge/License-mixed-lightgrey)](docs/THIRD_PARTY_NOTICES.md)

</div>

![StreamMAE pretrains a randomly initialised encoder on a continuous video stream with motion-biased crop selection, stream-aware regularisation and the MAE loss. It beats the streaming baselines on ADE20K and Cityscapes, matches i.i.d. MAE, and improves with longer streams and a larger backbone.](assets/teaser.png)

## Quick start

Our encoders load as plain [timm](https://github.com/huggingface/pytorch-image-models) models:

```python
import timm, torch
from PIL import Image

image = Image.open("example.jpg").convert("RGB")
model = timm.create_model("hf-hub:FunAILab/vit_base_patch16_224.streammae_wt95h", pretrained=True).eval()
transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
with torch.no_grad():
    features = model.forward_features(transform(image).unsqueeze(0))  # (1, 197, 768): [CLS] + patches
```

All models and their results are in the [model zoo](docs/MODEL_ZOO.md). Note that our
ViT-S has 12 attention heads, inherited from solo-learn (timm's default ViT-S has 6).
`hf-hub:` loading handles this.

## Installation

```bash
conda env create -f environment.yml
conda activate streammae
```

Python 3.11 and PyTorch 2.7.1 (CUDA 12.6), with the package versions we used for the
paper. Docker and Apptainer: [docs/INSTALL.md](docs/INSTALL.md).

## Data

* **WT++ video streams:** `python scripts/prepare_wt.py --out /data/wt_lmdbs` downloads
  the videos and stores one LMDB of JPEG frames per video. See [docs/DATA.md](docs/DATA.md).
* **ImageNet-100** (`train/`, `val/`) for the kNN probe we monitor during training. Turn
  it off with `offline_knn.enabled=false`.
* **ImageNet-1K** (`train/`), only for the `extra/mae_iid_in1k_*` configs.

## Pretraining

The configs use the number of GPUs we trained with, 4 or 2 (`devices`). All use a global
batch of 512. With a different number of GPUs, keep it at 512, e.g.
`devices=2 optimizer.batch_size=256`.

```bash
WT_DATA_DIR=/data/wt_lmdbs IN100_DIR=/data/imagenet100 CKPT_DIR=/ckpt \
python main_pretrain.py --config-path configs/pretrain --config-name streammae/vit_small_wt_london
```

There is one config per released model and one for each of the DINO and MoCo-v3
baselines: `streammae/`, `mae_baseline/`, `mae_iid/` and `extra/` (ImageNet-1K, DINO,
MoCo-v3).

* Checkpoints go to `$CKPT_DIR/<method>/<run id>/`. To be able to resume, add e.g.
  `checkpoint.latest_step_frequency=5000` (keeps a `last_<step>.ckpt`), then resume with
  `resume_from_checkpoint=<.../last_<step>.ckpt>`.
* `scripts/pretrain.sh` does the same on a cluster: it copies the videos to local disk
  and runs inside an Apptainer image (see its header).
* `python scripts/export_timm.py --out-dir my-encoder <run>.ckpt` exports an encoder in
  the format of the released models.

## Evaluation

```bash
# download a released encoder (or use a .ckpt from main_pretrain.py)
hf download FunAILab/vit_small_patch16_224.streammae_wt12h --local-dir vit_small_patch16_224.streammae_wt12h

# semantic segmentation: ADE20K or Cityscapes
CKPT=vit_small_patch16_224.streammae_wt12h/model.safetensors METHOD=mae ARCH=vit_small \
DATASET=cityscapes DATA_ROOT=/data/cityscapes OUTPUT_DIR=/results/cs bash scripts/eval_segmentation.sh

# depth: NYUv2 or KITTI
CKPT=vit_small_patch16_224.streammae_wt12h/model.safetensors METHOD=mae ARCH=vit_small \
DATASET=nyuv2 NYUV2_TAR=/data/nyu_depth_v2.tar OUTPUT_DIR=/results/nyu bash scripts/eval_depth.sh
```

The defaults are the paper settings. Data layout and options are in
[docs/EVALUATION.md](docs/EVALUATION.md). Heads up: the paper's depth numbers for the
ViT-S MAE models were computed with 6 instead of 12 attention heads. See the
[model zoo](docs/MODEL_ZOO.md#head-count-mismatch-in-our-depth-evaluation).

## Reproducibility

This is a cleaned-up version of the code we used for the paper, prepared with the help of
Claude Opus 5.5. We compared it with the original code on short runs and got the same
results. If you notice any issues or discrepancies, please open an issue or contact
ivan.martinovic@fer.hr.

## License

Our code is MIT licensed. Code adapted from other projects keeps its license, and files
derived from MAE and MoCo v3 (CC BY-NC 4.0) and the depth evaluation (FAIR Noncommercial
Research License) are for noncommercial research only. The model weights are released
under CC BY-NC 4.0. See [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## Acknowledgements

Our code builds on [solo-learn](https://github.com/vturrisi/solo-learn),
[benchmark-vfm-ss](https://github.com/tue-mps/benchmark-vfm-ss), the evaluation code of
[Pixio](https://github.com/facebookresearch/pixio), [MAE](https://github.com/facebookresearch/mae),
[MoCo v3](https://github.com/facebookresearch/moco-v3),
[DINO](https://github.com/facebookresearch/dino) and
[timm](https://github.com/huggingface/pytorch-image-models). Thanks to their authors!

## Citation

```bibtex
@inproceedings{martinovic2026streammae,
  title     = {I Have a Stream: Making Self-Supervised Learning Work on Continuous Video},
  author    = {Martinovi{\'c}, Ivan and Knobel, Lukas and Asano, Yuki M.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
