# Installation

One environment covers pretraining and both evaluations: Python 3.11, PyTorch 2.7.1 with
CUDA 12.6 wheels, and the package versions we used for the paper (`requirements.txt`).
You need an NVIDIA driver that supports CUDA 12.6.

**conda**

```bash
conda env create -f environment.yml
conda activate streammae
```

or `pip install -r requirements.txt` in any Python 3.11 environment.

**Docker**

```bash
docker build -t streammae .
docker run --gpus all --rm -it --shm-size=16g -v "$PWD":/workspace -v /data:/data \
    -e WT_DATA_DIR=/data/wt_lmdbs -e IN100_DIR=/data/imagenet100 -e CKPT_DIR=/data/ckpt streammae \
    python main_pretrain.py --config-path configs/pretrain --config-name streammae/vit_small_wt_london
```

The image only holds the environment. The repository is mounted at run time.

**Apptainer** (what we used on our cluster)

```bash
apptainer build streammae.sif streammae.def
IMAGE=$PWD/streammae.sif CONFIG=streammae/vit_small_wt_london \
LMDB_SRC_DIR=/data/wt_lmdbs IN100_DIR=/data/imagenet100 bash scripts/pretrain.sh
```

The launchers in `scripts/` run inside the image when `IMAGE` is set.
