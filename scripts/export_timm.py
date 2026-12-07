"""Export a pretrained encoder as a timm model (Hugging Face Hub folder layout).

Writes ``<out_dir>/model.safetensors`` (timm parameter names, the pretraining method
stored in the file metadata) and ``<out_dir>/config.json``, which is everything
``timm.create_model("hf-hub:<repo id>", pretrained=True)`` needs. The ViT-S of MAE and
MoCo-v3 has 12 attention heads while timm's ``vit_small_patch16_224`` has 6. The
weights have the same shapes either way, so ``config.json`` stores ``num_heads`` and
timm builds the right model. The segmentation and depth evaluations load the same
``model.safetensors`` (``CKPT=.../model.safetensors``).

The exported encoder is the one the paper evaluates: ``backbone`` for MAE, the
momentum teacher (``momentum_backbone``) for DINO and MoCo-v3, e.g.

    python scripts/export_timm.py --out-dir vit_small_patch16_224.streammae_wt12h \\
        RUN/streammae_vit_small_wt_london-<run id>-step=159953-ep=0.ckpt

Before writing, the script checks that timm's model gives the same features as the
solo-learn backbone it was trained as.
"""

import argparse
import json
import sys
from pathlib import Path

import timm
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solo.backbones import vit as vit_backbones  # noqa: E402

_ARCH_OF_WIDTH = {384: "vit_small", 768: "vit_base"}
_EVAL_PREFIX = {"mae": "backbone", "mocov3": "momentum_backbone", "dino": "momentum_backbone"}
_IMAGENET_MEAN, _IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def export(ckpt_path, out_dir, prefix=None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    method = vit_backbones.method_of_checkpoint(ckpt)
    if method is None:
        raise ValueError(f"cannot tell the pretraining method of {ckpt_path}")
    state_dict = ckpt["state_dict"]
    prefix = (prefix or _EVAL_PREFIX[method]).rstrip(".") + "."
    encoder = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    encoder.pop("n_averaged", None)
    if not encoder:
        raise ValueError(f"no {prefix}* weights in the checkpoint")

    width = encoder["pos_embed"].shape[-1]
    if width not in _ARCH_OF_WIDTH:
        raise ValueError(f"unsupported embedding width {width}")
    arch = _ARCH_OF_WIDTH[width]
    solo = getattr(vit_backbones, arch)(method)
    solo.load_state_dict(encoder, strict=True)
    num_heads = solo.blocks[0].attn.num_heads
    patch = solo.patch_embed.proj.kernel_size[0]
    timm_name = f"{arch}_patch{patch}_224"

    model = timm.create_model(timm_name, pretrained=False, num_heads=num_heads, num_classes=0)
    model.load_state_dict(encoder, strict=True)
    solo.eval(), model.eval()
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        diff = (solo.forward_features(x) - model.forward_features(x)).abs().max().item()
    if diff > 1e-5:
        raise RuntimeError(f"timm {timm_name} features differ from the solo-learn backbone (max {diff:.3g})")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"),
              metadata={"method": method, "arch": arch, "format": "timm"})
    config = {
        "architecture": timm_name,
        "num_classes": 0,
        "num_features": width,
        "global_pool": "token",
        "model_args": {"num_heads": num_heads},
        "pretrained_cfg": {
            "input_size": [3, 224, 224], "interpolation": "bicubic", "crop_pct": 0.9,
            "mean": list(_IMAGENET_MEAN), "std": list(_IMAGENET_STD),  # as in pretraining
            "num_classes": 0, "first_conv": "patch_embed.proj", "classifier": "head",
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{out_dir}: {timm_name} num_heads={num_heads} method={method} (encoder '{prefix[:-1]}', "
          f"from {Path(ckpt_path).name}), timm vs solo-learn features max|diff|={diff:.3g}")
    return method, arch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="solo-learn Lightning .ckpt written by main_pretrain.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix", default=None,
                   help="encoder in the checkpoint (default: backbone for MAE, momentum_backbone otherwise)")
    args = p.parse_args()
    export(args.checkpoint, args.out_dir, args.prefix)


if __name__ == "__main__":
    main()
