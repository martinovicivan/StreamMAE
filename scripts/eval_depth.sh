#!/usr/bin/env bash
# NYUv2 / KITTI monocular depth with a DPT head and the encoder fine-tuned
# (eval/depth, Pixio protocol). Crop size and depth range come from
# eval/depth/monodepth/configs/<DATASET>_dpt.yaml.
#
# Run on a GPU node.
#
# Required:
#   CKPT        Lightning .ckpt from main_pretrain.py or an encoder-only file
#               (see docs/EVALUATION.md)
#   OUTPUT_DIR  new or empty results directory
#   and one of:
#   DATA_ROOT   extracted nyu_depth_v2/ (sync/, official_splits/) or kitti/
#               (images/, annotations/) folder
#   NYUV2_TAR / KITTI_TAR  archive with that top-level folder, extracted into
#               $STAGE_DIR (default: $TMPDIR)
# Optional (default):
#   ARCH=vit_small|vit_base (vit_small)
#   METHOD=mae|mocov3|dino (mae), must match the checkpoint
#   DATASET=nyuv2|kitti (nyuv2)
#   IMAGE       Apptainer .sif. If set, runs inside it with the used directories bound
#   ENCODER_IMPL=solo|legacy (solo). The legacy encoder (MAE only) is the timm ViT used for
#               the paper's ViT-S MAE depth numbers (see docs/MODEL_ZOO.md)
#   Paper settings: EPOCHS=60 BATCH_SIZE=32 LR=0.0001 BACKBONE_LR_FACTOR=0.5
#               DTYPE=bf16 SEED=0 NUM_WORKERS=4 (per GPU) NUM_GPUS=1
#   CKPT_PREFIX encoder in the checkpoint (backbone for mae, momentum_backbone
#               for dino / mocov3)
#   REPO_ROOT   (this repository)
#   Extra arguments are passed to eval_monodepth.py.
set -euo pipefail

: "${CKPT:?Set CKPT to the pretrained checkpoint}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new results directory}"

ARCH=${ARCH:-vit_small}
METHOD=${METHOD:-mae}
DATASET=${DATASET:-nyuv2}
ENCODER_IMPL=${ENCODER_IMPL:-solo}
LR=${LR:-0.0001}
EPOCHS=${EPOCHS:-60}
BATCH_SIZE=${BATCH_SIZE:-32}
BACKBONE_LR_FACTOR=${BACKBONE_LR_FACTOR:-0.5}
DTYPE=${DTYPE:-bf16}
SEED=${SEED:-0}
NUM_WORKERS=${NUM_WORKERS:-4}
NUM_GPUS=${NUM_GPUS:-1}
case "${METHOD}" in dino|mocov3) default_prefix=momentum_backbone ;; *) default_prefix=backbone ;; esac
CKPT_PREFIX=${CKPT_PREFIX-${default_prefix}}

case "${ARCH}" in vit_small|vit_base) ;; *) echo "ARCH must be vit_small or vit_base" >&2; exit 1 ;; esac
case "${METHOD}" in mae|mocov3|dino) ;; *) echo "METHOD must be mae, mocov3 or dino" >&2; exit 1 ;; esac
case "${DATASET}" in
  nyuv2) data_tar=${NYUV2_TAR:-}; data_tar_var=NYUV2_TAR; data_dir_name=nyu_depth_v2 ;;
  kitti) data_tar=${KITTI_TAR:-}; data_tar_var=KITTI_TAR; data_dir_name=kitti ;;
  *) echo "DATASET must be nyuv2 or kitti" >&2; exit 1 ;;
esac
[[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPUS must be positive" >&2; exit 1; }
case "${ENCODER_IMPL}" in
  solo) ;;
  legacy) [[ "${METHOD}" == mae ]] || { echo "ENCODER_IMPL=legacy only applies to METHOD=mae" >&2; exit 1; } ;;
  *) echo "ENCODER_IMPL must be solo or legacy" >&2; exit 1 ;;
esac

REPO_ROOT=${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}
DEPTH_DIR="${REPO_ROOT}/eval/depth"
CONFIG="eval/depth/monodepth/configs/${DATASET}_dpt.yaml"
[[ -f "${REPO_ROOT}/${CONFIG}" ]] || { echo "Missing ${REPO_ROOT}/${CONFIG} (set REPO_ROOT)" >&2; exit 1; }
[[ -f "${CKPT}" ]] || { echo "Checkpoint not found: ${CKPT}" >&2; exit 1; }
CKPT=$(cd -- "$(dirname -- "${CKPT}")" && pwd -P)/$(basename -- "${CKPT}")

if [[ -z "${DATA_ROOT:-}" ]]; then
  [[ -n "${data_tar}" ]] || {
    echo "Set DATA_ROOT (extracted ${data_dir_name}/) or ${data_tar_var} (archive)" >&2
    exit 1
  }
  STAGE_DIR=${STAGE_DIR:-${TMPDIR:?Set STAGE_DIR or TMPDIR for extracting ${data_tar_var}}}
  mkdir -p -- "${STAGE_DIR}"
  if [[ ! -f "${STAGE_DIR}/.${data_dir_name}.ready" ]]; then
    echo "Extracting ${data_tar} into ${STAGE_DIR}"
    tar -xf "${data_tar}" -C "${STAGE_DIR}"
    touch "${STAGE_DIR}/.${data_dir_name}.ready"
  fi
  DATA_ROOT="${STAGE_DIR}/${data_dir_name}"
fi
[[ -d "${DATA_ROOT}" ]] || { echo "Missing dataset: ${DATA_ROOT}" >&2; exit 1; }
DATA_ROOT=$(cd -- "${DATA_ROOT}" && pwd -P)
for split in train val; do
  read -r rgb depth < "${DEPTH_DIR}/monodepth/splits/${DATASET}/${split}.txt"
  [[ -s "${DATA_ROOT}/${rgb}" && -s "${DATA_ROOT}/${depth}" ]] || {
    echo "${DATA_ROOT} does not match the bundled ${split} split (missing ${rgb})" >&2
    exit 1
  }
done

if [[ -d "${OUTPUT_DIR}" && -n "$(ls -A -- "${OUTPUT_DIR}")" ]]; then
  echo "Use a new/empty OUTPUT_DIR to avoid overwriting a run" >&2
  exit 1
fi
mkdir -p -- "${OUTPUT_DIR}"
OUTPUT_DIR=$(cd -- "${OUTPUT_DIR}" && pwd -P)
if [[ -n "${IMAGE:-}" ]]; then
  [[ -f "${IMAGE}" ]] || { echo "Missing image: ${IMAGE}" >&2; exit 1; }
  IMAGE=$(cd -- "$(dirname -- "${IMAGE}")" && pwd -P)/$(basename -- "${IMAGE}")
fi

cmd=(
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" eval/depth/eval_monodepth.py
  --config "${CONFIG}"
  --data-root "${DATA_ROOT}" --output-dir "${OUTPUT_DIR}"
  --method "${METHOD}" --arch "${ARCH}" --encoder_impl "${ENCODER_IMPL}"
  --pretrained_ckp "${CKPT}" --ckpt_prefix "${CKPT_PREFIX}"
  --seed "${SEED}" --num-workers "${NUM_WORKERS}"
  --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}"
  --lr "${LR}" --dtype "${DTYPE}"
  --fft_backbone_lr_factor "${BACKBONE_LR_FACTOR}"
  "$@"
)

echo "Dataset=${DATASET} arch=${ARCH} method=${METHOD} encoder_impl=${ENCODER_IMPL} seed=${SEED} GPUs=${NUM_GPUS} workers/GPU=${NUM_WORKERS}"
echo "Checkpoint=${CKPT} (prefix='${CKPT_PREFIX}') data=${DATA_ROOT} output=${OUTPUT_DIR} image=${IMAGE:-<none>}"

cd -- "${REPO_ROOT}"
if [[ -n "${IMAGE:-}" ]]; then
  binds="${REPO_ROOT},${DATA_ROOT},$(dirname -- "${CKPT}"),${OUTPUT_DIR}"
  # also bind the target of a symlinked checkpoint (e.g. in a Hugging Face cache)
  target_dir=$(dirname -- "$(readlink -f -- "${CKPT}")")
  [[ ",${binds}," == *",${target_dir},"* ]] || binds+=",${target_dir}"
  exec apptainer exec --nv --bind "${binds}" --pwd "${REPO_ROOT}" \
    --env "PYTHONPATH=${REPO_ROOT}" "${IMAGE}" "${cmd[@]}"
else
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  exec "${cmd[@]}"
fi
