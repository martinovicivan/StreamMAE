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
# Modified for StreamMAE: unknown methods raise instead of falling back to the default ViT.

import torch

from . import vit, vit_mae, vit_mocov3

# ViT implementation used by each method. The default timm ViT (vit.py) has 6 heads
# for ViT-S (as in DINO). The MAE and MoCo-v3 ViT-S have 12.
_VIT_MODULES = {"dino": vit, "mae": vit_mae, "mocov3": vit_mocov3}


def _build(method: str, arch: str, **kwargs):
    if method not in _VIT_MODULES:
        raise ValueError(f"Unknown method {method!r}, expected one of {sorted(_VIT_MODULES)}")
    return getattr(_VIT_MODULES[method], arch)(**kwargs)


def vit_tiny(method, **kwargs):
    return _build(method, "vit_tiny", **kwargs)


def vit_small(method, **kwargs):
    return _build(method, "vit_small", **kwargs)


def vit_base(method, **kwargs):
    return _build(method, "vit_base", **kwargs)


def vit_large(method, **kwargs):
    return _build(method, "vit_large", **kwargs)


def method_of_checkpoint(ckpt: dict):
    """Returns the pretraining method of a loaded checkpoint, or None if it cannot be read.

    Uses the "method" metadata entry of exported encoders, else the method-specific
    modules in the state dict.
    """
    if "method" in ckpt:
        return ckpt["method"]
    state_dict = ckpt.get("state_dict", ckpt)
    prefixes = {k.split(".", 1)[0] for k in state_dict}
    if "decoder" in prefixes:
        return "mae"
    if "predictor" in prefixes:
        return "mocov3"
    if "momentum_head" in prefixes:
        return "dino"
    return None


def check_checkpoint_method(ckpt: dict, method: str, ckpt_path: str = "") -> None:
    """Raises if the checkpoint was pretrained with another method than `method`.

    The method selects the ViT implementation and hence the number of attention heads
    (ViT-S: 12 for MAE / MoCo-v3, 6 for DINO), which strict weight loading cannot detect.
    """
    found = method_of_checkpoint(ckpt)
    if found is None:
        print(f"Note: the pretraining method of {ckpt_path or 'the checkpoint'} cannot be read "
              f"from its keys. Using method={method!r} as given.")
    elif found != method:
        raise ValueError(
            f"{ckpt_path or 'The checkpoint'} was pretrained with method={found!r}, "
            f"but method={method!r} was given."
        )


def load_encoder_state_dict(ckpt_path: str, method: str, ckpt_prefix: str = "backbone") -> dict:
    """Loads encoder weights for evaluation.

    Accepts a Lightning ``.ckpt`` (or a plain state dict), from which the keys under
    ``ckpt_prefix`` are taken (``backbone``, ``momentum_backbone`` for the DINO / MoCo-v3
    teacher, or ``''`` for no prefix), or a ``.safetensors`` encoder written by
    scripts/export_timm.py, for which ``ckpt_prefix`` is ignored. Raises if the checkpoint
    was pretrained with another method than ``method``.
    """
    if str(ckpt_path).endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(ckpt_path, framework="pt") as f:
            metadata = f.metadata() or {}
            state_dict = {k: f.get_tensor(k) for k in f.keys()}
        if metadata.get("format") != "timm" or "method" not in metadata:
            raise ValueError(f"{ckpt_path} is not an encoder written by scripts/export_timm.py "
                             f"(metadata {metadata})")
        check_checkpoint_method(metadata, method, ckpt_path)
        if ckpt_prefix:
            print(f"Note: {ckpt_path} is an exported encoder (the evaluated one), so "
                  f"ckpt_prefix={ckpt_prefix!r} is not used.")
        return state_dict

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    check_checkpoint_method(ckpt, method, ckpt_path)
    if ckpt_prefix:
        prefix = ckpt_prefix.rstrip(".") + "."
        state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if not state_dict:
            raise ValueError(
                f"No keys with prefix {ckpt_prefix!r} in {ckpt_path!r} (use backbone, "
                "momentum_backbone for the DINO / MoCo-v3 teacher, or '' for no prefix)."
            )
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    state_dict.pop("n_averaged", None)
    return state_dict


__all__ = [
    "vit_tiny", "vit_small", "vit_base", "vit_large",
    "method_of_checkpoint", "check_checkpoint_method", "load_encoder_state_dict",
]
