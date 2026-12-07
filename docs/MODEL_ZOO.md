# Model zoo

All encoders are in our [Hugging Face collection](https://huggingface.co/collections/FunAILab/streammae)
and load with timm, see the [README](../README.md#quick-start). They are encoders only (no
MAE decoder, no classifier).

Paper results with full fine-tuning: ImageNet-1K top-1, Cityscapes and ADE20K mIoU
(linear head), NYUv2 and KITTI depth RMSE (DPT head, mean ± std over two seeds).

| Model | Method | Arch | Data | IN-1K ↑ | CS ↑ | ADE ↑ | NYUv2 ↓ | KITTI ↓ |
|---|---|---|---|---|---|---|---|---|
| [vit_small_patch16_224.streammae_wt12h](https://huggingface.co/FunAILab/vit_small_patch16_224.streammae_wt12h) | StreamMAE | ViT-S/16 | WT++12h | 77.5 | 63.8 | 26.1 | 0.694 ± 0.003* | 3.976 ± 0.012* |
| [vit_small_patch16_224.streammae_wt25h](https://huggingface.co/FunAILab/vit_small_patch16_224.streammae_wt25h) | StreamMAE | ViT-S/16 | WT++25h | 78.1 | 67.1 | 28.4 | 0.659 ± 0.003* | 3.747 ± 0.048* |
| [vit_small_patch16_224.streammae_wt50h](https://huggingface.co/FunAILab/vit_small_patch16_224.streammae_wt50h) | StreamMAE | ViT-S/16 | WT++50h | 78.2 | 67.5 | 29.0 | 0.656 ± 0.001* | 3.895 ± 0.041* |
| [vit_small_patch16_224.streammae_wt95h](https://huggingface.co/FunAILab/vit_small_patch16_224.streammae_wt95h) | StreamMAE | ViT-S/16 | WT++95h | 78.4 | 68.0 | 29.5 | 0.646 ± 0.003* | 3.765 ± 0.047* |
| [vit_base_patch16_224.streammae_wt12h](https://huggingface.co/FunAILab/vit_base_patch16_224.streammae_wt12h) | StreamMAE | ViT-B/16 | WT++12h | 81.1 | 69.0 | 32.7 | 0.655 ± 0.002 | 3.797 ± 0.006 |
| [vit_base_patch16_224.streammae_wt25h](https://huggingface.co/FunAILab/vit_base_patch16_224.streammae_wt25h) | StreamMAE | ViT-B/16 | WT++25h | 81.6 | 72.5 | 35.0 | 0.617 ± 0.003 | 3.619 ± 0.009 |
| [vit_base_patch16_224.streammae_wt50h](https://huggingface.co/FunAILab/vit_base_patch16_224.streammae_wt50h) | StreamMAE | ViT-B/16 | WT++50h | 81.9 | 73.8 | 35.6 | 0.600 ± 0.003 | 3.620 ± 0.023 |
| [vit_base_patch16_224.streammae_wt95h](https://huggingface.co/FunAILab/vit_base_patch16_224.streammae_wt95h) | StreamMAE | ViT-B/16 | WT++95h | 82.0 | 74.0 | 36.5 | 0.584 ± 0.002 | 3.496 ± 0.009 |
| [vit_base_patch16_224.streammae_wt95h_avg](https://huggingface.co/FunAILab/vit_base_patch16_224.streammae_wt95h_avg) | StreamMAE (weight avg.) | ViT-B/16 | WT++95h | 81.9 | 75.5 | 37.0 | – | – |
| [vit_small_patch16_224.mae_baseline_wt12h](https://huggingface.co/FunAILab/vit_small_patch16_224.mae_baseline_wt12h) | Streaming MAE | ViT-S/16 | WT++12h | 77.1 | 61.3 | 23.9 | 0.742 ± 0.002* | 4.211 ± 0.137* |
| [vit_base_patch16_224.mae_baseline_wt12h](https://huggingface.co/FunAILab/vit_base_patch16_224.mae_baseline_wt12h) | Streaming MAE | ViT-B/16 | WT++12h | 80.0 | 58.2 | 26.2 | 0.753 ± 0.005 | 4.543 ± 0.046 |
| [vit_small_patch16_224.mae_iid_wt12h](https://huggingface.co/FunAILab/vit_small_patch16_224.mae_iid_wt12h) | i.i.d. MAE | ViT-S/16 | WT++12h | 77.0 | 63.5 | 25.9 | 0.701 ± 0.004* | 4.070 ± 0.006* |
| [vit_base_patch16_224.mae_iid_wt12h](https://huggingface.co/FunAILab/vit_base_patch16_224.mae_iid_wt12h) | i.i.d. MAE | ViT-B/16 | WT++12h | 81.2 | 67.8 | 32.9 | 0.675 ± 0.004 | 3.855 ± 0.048 |
| [vit_small_patch16_224.mae_iid_in1k](https://huggingface.co/FunAILab/vit_small_patch16_224.mae_iid_in1k) | i.i.d. MAE | ViT-S/16 | ImageNet-1K | 77.4 | 64.0 | 26.9 | 0.656 ± 0.004* | 3.854 ± 0.008* |
| [vit_base_patch16_224.mae_iid_in1k](https://huggingface.co/FunAILab/vit_base_patch16_224.mae_iid_in1k) | i.i.d. MAE | ViT-B/16 | ImageNet-1K | 81.5 | 72.3 | 35.9 | 0.588 ± 0.003 | 3.771 ± 0.039 |

\* evaluated with 6 attention heads, see [below](#head-count-mismatch-in-our-depth-evaluation).
`_avg` is the element-wise mean of the weights of four checkpoints of our ViT-B WT++95h
run, saved at 40, 60, 80 and 100% of training (`vit_base_patch16_224.streammae_wt95h` is
the 100% one). The `streammae/vit_base_wt95h` config saves a checkpoint every 20%.
The DINO and MoCo-v3 baselines can be retrained with `configs/pretrain/extra/`, but we
don't release their weights.

## ViT-S has 12 heads

Our ViT-S comes from solo-learn and has **12 attention heads**, while timm's
`vit_small_patch16_224` has 6. The weights have the same shapes, so loading them into a
6-head model works without any error, but gives different features. `hf-hub:` loading
sets `num_heads=12` from `config.json`. If you build the model yourself, set it, and the
ImageNet mean/std:

```python
model = timm.create_model(
    "vit_small_patch16_224", num_heads=12, num_classes=0, pretrained=True,
    pretrained_cfg_overlay=dict(file="model.safetensors", custom_load=False,
                                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
```

## Head-count mismatch in our depth evaluation

solo-learn's MAE (and MoCo-v3) ViT-S uses 12 attention heads, while the standard ViT-S
(timm, DINO) uses 6. After the paper, we noticed that our depth evaluation built the
standard 6-head ViT-S, so all ViT-S models of the MAE family (i.i.d. MAE, Streaming
MAE and our StreamMAE) were fine-tuned with a different head count than they were
pretrained with. ViT-B has 12 heads either way, and DINO and MoCo-v3 were evaluated with
the right number of heads.

The mismatch also hurt our StreamMAE checkpoints: with the correct 12 heads, StreamMAE
improves on both NYUv2 and KITTI. We re-ran the most important evaluations, the
WT++12h ViT-S models (RMSE, lower is better, mean ± std over two seeds):

| Model | NYUv2, paper (6 heads) | NYUv2, 12 heads | KITTI, paper (6 heads) | KITTI, 12 heads |
|---|---|---|---|---|
| StreamMAE | 0.694 ± 0.003 | **0.677 ± 0.001** | 3.976 ± 0.012 | **3.944 ± 0.029** |
| i.i.d. MAE | 0.701 ± 0.004 | 0.708 ± 0.008 | 4.070 ± 0.006 | 4.160 ± 0.012 |
| Streaming MAE | 0.742 ± 0.002 | 0.726 ± 0.000 | 4.211 ± 0.137 | 4.153 ± 0.028 |

StreamMAE stays the best in every column. On KITTI the two baselines swap places, and
the gap between them is within seed noise. The code now uses 12 heads.
To reproduce the paper numbers, run `scripts/eval_depth.sh` with `ENCODER_IMPL=legacy`.
