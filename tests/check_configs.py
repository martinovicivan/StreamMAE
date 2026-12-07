"""Sanity checks that need no data or GPU.

* every run config (streammae/, mae_baseline/, mae_iid/, extra/) composes with Hydra,
  passes the config parser of ``main_pretrain.py`` and builds its model.
* invalid sampler / device settings raise.
* the IID sampler continues the uninterrupted batch sequence after a resume.
* the evaluations refuse a checkpoint of another pretraining method.
* scripts/export_timm.py writes an encoder that timm and the evaluations load (12 heads
  for the MAE ViT-S).

Usage::

    python tests/check_configs.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydra import compose, initialize_config_dir  # noqa: E402

import main_pretrain  # noqa: E402
from solo.backbones.vit import check_checkpoint_method, load_encoder_state_dict, vit_small  # noqa: E402
from solo.data.broadcast_uniform_sampler import BroadcastUniformBatchSampler  # noqa: E402

CONFIG_DIR = ROOT / "configs" / "pretrain"
RUN_CONFIG_GROUPS = ("streammae", "mae_baseline", "mae_iid", "extra")


def _compose(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.2"):
        return compose(config_name=name, overrides=list(overrides))


def check_configs():
    names = sorted(
        f"{group}/{p.stem}" for group in RUN_CONFIG_GROUPS for p in (CONFIG_DIR / group).glob("*.yaml")
    )
    assert names, "no configs found"
    for name in names:
        cfg = main_pretrain.initialize_config(_compose(name))
        model = main_pretrain.instantiate_model(cfg)
        heads = model.backbone.blocks[0].attn.num_heads
        if cfg.backbone.name == "vit_small":
            assert heads == (6 if cfg.method == "dino" else 12), (name, heads)
        d = cfg.data
        videos = len(d.videoframe_cities) if d.videoframe_cities else "all folders"
        print(
            f"ok  {name}: {cfg.method} {cfg.backbone.name} ({heads} heads) "
            f"bs={cfg.optimizer.batch_size}x{cfg.devices} lr={cfg.optimizer.lr:.3g} "
            f"videos={videos} sampler={d.sampler} motion_crop={d.get('videoframe_motion_crop_enabled')}"
        )


def check_invalid_settings_raise():
    for override in (
        "data.videoframe_cont=false",                              # no sampler selected
        "data.uniform_ddp_sampler=true",                           # IID together with the stream
        "devices=auto",                                            # lr scaling needs the GPU count
        "max_epochs=2",                                            # one pass over the stream
    ):
        cfg = _compose("streammae/vit_small_wt_london", [override])
        try:
            main_pretrain.initialize_config(cfg)
        except (ValueError, AssertionError) as err:
            print(f"ok  {override} raises: {err}")
        else:
            raise AssertionError(f"{override} was silently accepted")


def check_iid_sampler_resume():
    full = list(BroadcastUniformBatchSampler(1000, 16, seed=5, num_batches=12))
    resumed = list(BroadcastUniformBatchSampler(1000, 16, seed=5, num_batches=12, start_step=7))
    assert resumed == full[7:], "IID sampler does not continue after resume"
    print("ok  IID sampler resume continues the uninterrupted sequence")


def check_method_mismatch_raises():
    check_checkpoint_method({"backbone.x": 0, "decoder.y": 0}, "mae")
    for keys, wrong in ((("decoder.y",), "dino"), (("predictor.y",), "mae"), (("momentum_head.y",), "mocov3")):
        try:
            check_checkpoint_method({k: 0 for k in keys}, wrong)
        except ValueError as err:
            print(f"ok  method={wrong} for a {keys[0].split('.')[0]} checkpoint raises: {err}")
        else:
            raise AssertionError(f"method={wrong} accepted for {keys}")


def check_export_timm():
    import json
    import tempfile

    import timm
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_timm import export

    backbone = vit_small("mae")
    sd = {f"backbone.{k}": v for k, v in backbone.state_dict().items()}
    sd["decoder.weight"] = torch.zeros(1)  # marks an MAE checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        torch.save({"state_dict": sd}, tmp / "run.ckpt")
        export(tmp / "run.ckpt", tmp / "export")
        encoder = load_encoder_state_dict(str(tmp / "export" / "model.safetensors"), "mae")
        assert all(torch.equal(encoder[k[len("backbone."):]], v) for k, v in sd.items() if k.startswith("backbone."))
        try:
            load_encoder_state_dict(str(tmp / "export" / "model.safetensors"), "dino")
        except ValueError as err:
            assert "was pretrained with method='mae'" in str(err), err
        else:
            raise AssertionError("method=dino accepted for an exported MAE encoder")
        config = json.loads((tmp / "export" / "config.json").read_text())
        model = timm.create_model(config["architecture"], num_classes=0, **config["model_args"])
        model.load_state_dict(encoder, strict=True)
        assert model.blocks[0].attn.num_heads == 12
    print("ok  export_timm: timm (12 heads) and the evaluations load the encoder, method checked")


def main():
    check_configs()
    check_invalid_settings_raise()
    check_iid_sampler_resume()
    check_method_mismatch_raises()
    check_export_timm()
    print("all checks passed")


if __name__ == "__main__":
    main()
