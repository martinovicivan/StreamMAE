# Data

## WT++ video streams

WT++ is made of 58 walking-tour videos from YouTube: the 9 city videos of
[Walking Tours](https://huggingface.co/datasets/shawshankvkt/Walking_Tours) and 49 that we
added. `scripts/wt_videos.csv` lists them, with the seconds of intro we skip (the same list
is on [Hugging Face](https://huggingface.co/datasets/FunAILab/WalkingToursPP)).

| Stream | Videos (in order) | Config |
|---|---|---|
| WT++12h | London | `configs/pretrain/cities/wt_london.yaml` |
| WT++25h | London + 9 more | `configs/pretrain/cities/wt25h.yaml` |
| WT++50h | London + 25 more | `configs/pretrain/cities/wt50h.yaml` |
| WT++95h | all 58 | `configs/pretrain/cities/wt95h.yaml` |

### Preparing the videos

`scripts/prepare_wt.py` does what we did for the paper, for every video:

1. download the 720p H.264 video stream from YouTube (format 298, 1280x720 at 60 fps, no
   audio) with yt-dlp.
2. skip the intro and extract JPEG frames at 30 fps:
   `ffmpeg -ss <start_trim_s> -i <video>.mp4 -map 0:v:0 -an -vf fps=30 -q:v 4 -start_number 0 %09d.jpg`.
3. store the frames in `<video>.lmdb`: the JPEG bytes of frame `i` under `frame/{i:09d}` and
   the number of frames under `__len__`.

It needs ffmpeg (5.1 or newer) and yt-dlp:

```bash
conda install -c conda-forge ffmpeg && pip install yt-dlp

python scripts/prepare_wt.py --check                                    # are all videos available?
python scripts/prepare_wt.py --out /data/wt_lmdbs --videos London       # WT++12h only
python scripts/prepare_wt.py --out /data/wt_lmdbs                       # all 58 videos
```

This writes `/data/wt_lmdbs/<video>.lmdb`. Finished videos are skipped, so you can rerun the
command after an interruption. `--download-only` only downloads (to `<out>/raw/`), a
second run without it then does the rest.

**Disk space.** We store all frames at 30 fps because we tried several frame rates, and
training reads every 8th frame (`data.videoframe_step: 8`, i.e. 3.75 fps). This takes
about 1.3 TB for all videos (about 220 GB for London). If disk space is limited, extract
only those frames with `--every 8` (about 160 GB in total) and train with
`data.videoframe_step=1`. The model sees exactly the same frames. While a video is
processed, its JPEGs and LMDB need about twice its final size.

### Using the videos

Point `WT_DATA_DIR` to the folder with the LMDBs. The configs list the videos by name:

```bash
WT_DATA_DIR=/data/wt_lmdbs IN100_DIR=/data/imagenet100 CKPT_DIR=/ckpt \
python main_pretrain.py --config-path configs/pretrain --config-name streammae/vit_small_wt_london

# videos prepared with --every 8
... --config-name streammae/vit_small_wt_london data.videoframe_step=1
```

With `scripts/pretrain.sh`, set `LMDB_SRC_DIR=/data/wt_lmdbs` instead: it copies the videos
of the config to local disk first. To train on your own list of videos, override
`data.videoframe_cities='[Venice,Tokyo]'`. Any other video works the same way, as an LMDB
like above or as a folder of JPEG frames (`data.videoframe_backend=image_folder`).

### Good to know

* YouTube re-encodes videos over time and ffmpeg / yt-dlp versions differ, so your frames
  will be very close to ours, but not byte-identical.
* Please respect the terms of the video owners and of YouTube, and also cite Walking Tours
  ([Venkataramanan et al., ICLR 2024](https://arxiv.org/abs/2310.08584)) when you use WT++.

## ImageNet

* **ImageNet-100** (folder with `train/` and `val/`, `IN100_DIR`) for the kNN probe we
  monitor during pretraining. Turn it off with `offline_knn.enabled=false`.
* **ImageNet-1K** (`train/` folder, `IN1K_TRAIN_DIR`), only for the
  `extra/mae_iid_in1k_*` configs.

The evaluation datasets are described in [EVALUATION.md](EVALUATION.md).
