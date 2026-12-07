# Third-party code

This repository adapts code from the following projects. Every adapted file keeps
its original copyright header (where it had one) and says where it comes from. Most also
have a short note on what we changed.

| Code here | Source | License |
|---|---|---|
| `main_pretrain.py`, `solo/` | solo-learn (<https://github.com/vturrisi/solo-learn>) | MIT (notice in each file header) |
| `solo/backbones/vit/vit_mae.py`, `MAEDecoder` in `solo/methods/mae.py`, `solo/losses/mae.py`, the sin-cos position embeddings in `solo/utils/misc.py`, `eval/depth/common/models_vit_legacy.py` | MAE (<https://github.com/facebookresearch/mae>), via solo-learn | CC BY-NC 4.0 |
| `solo/backbones/vit/vit_mocov3.py`, `solo/methods/mocov3.py`, `solo/losses/mocov3.py` | MoCo v3 (<https://github.com/facebookresearch/moco-v3>), via solo-learn | CC BY-NC 4.0 |
| `solo/methods/dino.py`, `solo/losses/dino.py` | DINO (<https://github.com/facebookresearch/dino>), via solo-learn | Apache 2.0 |
| `solo/backbones/vit/vit.py`, `trunc_normal_` in `solo/utils/misc.py` | timm (<https://github.com/huggingface/pytorch-image-models>) / PyTorch, via solo-learn | Apache 2.0 / BSD |
| `solo/utils/lr_scheduler.py` | Lightning Bolts (<https://github.com/Lightning-Universe/lightning-bolts>), via solo-learn | Apache 2.0 |
| `eval/segmentation/` | benchmark-vfm-ss (<https://github.com/tue-mps/benchmark-vfm-ss>) | MIT, `eval/segmentation/LICENSE` |
| `eval/depth/` | evaluation code of Pixio (<https://github.com/facebookresearch/pixio>, Meta Platforms, Inc.), which credits MiDaS / DPT, UniMatch V2, ZoeDepth and DINO | FAIR Noncommercial Research License, `eval/depth/LICENSE` |

The files derived from MAE and MoCo v3 and everything in `eval/depth/` may only be
used for noncommercial research.
