#!/usr/bin/env bash
# Linear semantic segmentation (ADE20K / Cityscapes) with the encoder fine-tuned,
# following the benchmark-vfm-ss protocol (eval/segmentation): fp16 mixed
# precision, 40k (ADE20K) / 20k (Cityscapes) iterations, no torch.compile.
#
# Run on a GPU node.
#
# Required:
#   CKPT        Lightning .ckpt from main_pretrain.py or an encoder-only file
#               (see docs/EVALUATION.md)
#   DATA_ROOT   directory with the dataset zips
#                 ade20k:     ADEChallengeData2016.zip
#                 cityscapes: leftImg8bit_trainvaltest.zip, gtFine_trainvaltest.zip
#   OUTPUT_DIR  results directory (<DATASET>_results.txt)
# Optional (default):
#   ARCH=vit_small|vit_base (vit_small)
#   METHOD=mae|mocov3|dino (mae), must match the checkpoint
#   DATASET=ade20k|cityscapes (ade20k)
#   IMAGE       Apptainer .sif. If set, runs inside it with the used directories bound
#   STAGE_DIR   copy the zips to $STAGE_DIR/<DATASET> first
#   LOG_DIR     Lightning logs (${TMPDIR:-$OUTPUT_DIR}/seg_logs/<run name>)
#   Paper settings: BATCH_SIZE=16 LR=0.0001 ENC_LR_MULT=0.5 SEED=0 DEVICES=1
#               ACCUMULATE_GRAD_BATCHES=1 NUM_WORKERS=32 (changes the augmentation RNG)
#   CKPT_PREFIX encoder in the checkpoint (backbone for mae, momentum_backbone
#               for dino / mocov3)
#   SAVE_FINETUNED_CKPT=false (true writes finetuned_last.ckpt to OUTPUT_DIR)
#   ALLOW_APPEND=0 (1 appends to an existing results file)
#   USE_WANDB=0 (1 logs to W&B)   PYTHON=python   REPO_ROOT (this repository)
#   Extra arguments are passed to `main.py fit` (LightningCLI overrides).
set -euo pipefail

: "${CKPT:?Set CKPT to the pretrained checkpoint}"
: "${DATA_ROOT:?Set DATA_ROOT to the directory containing the dataset zips}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the results directory}"

ARCH=${ARCH:-vit_small}
METHOD=${METHOD:-mae}
DATASET=${DATASET:-ade20k}
BATCH_SIZE=${BATCH_SIZE:-16}
LR=${LR:-0.0001}
ENC_LR_MULT=${ENC_LR_MULT:-0.5}
SEED=${SEED:-0}
NUM_WORKERS=${NUM_WORKERS:-32}
case "${METHOD}" in dino|mocov3) default_prefix=momentum_backbone ;; *) default_prefix=backbone ;; esac
CKPT_PREFIX=${CKPT_PREFIX-${default_prefix}}
ACCUMULATE_GRAD_BATCHES=${ACCUMULATE_GRAD_BATCHES:-1}
DEVICES=${DEVICES:-1}
PYTHON=${PYTHON:-python}
USE_WANDB=${USE_WANDB:-0}
SAVE_FINETUNED_CKPT=$(tr "[:upper:]" "[:lower:]" <<< "${SAVE_FINETUNED_CKPT:-false}")
case "${SAVE_FINETUNED_CKPT}" in true|false) ;; *) echo "SAVE_FINETUNED_CKPT must be true or false" >&2; exit 1 ;; esac

case "${ARCH}" in vit_small|vit_base) ;; *) echo "ARCH must be vit_small or vit_base" >&2; exit 1 ;; esac
case "${METHOD}" in mae|mocov3|dino) ;; *) echo "METHOD must be mae, mocov3 or dino" >&2; exit 1 ;; esac
case "${DATASET}" in
  ade20k) required_zips=(ADEChallengeData2016.zip) ;;
  cityscapes) required_zips=(leftImg8bit_trainvaltest.zip gtFine_trainvaltest.zip) ;;
  *) echo "DATASET must be ade20k or cityscapes" >&2; exit 1 ;;
esac

REPO_ROOT=${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}
SEG_DIR="${REPO_ROOT}/eval/segmentation"
CONFIG="configs/${DATASET}_linear_semantic.yaml"
[[ -f "${SEG_DIR}/${CONFIG}" ]] || { echo "Missing ${SEG_DIR}/${CONFIG} (set REPO_ROOT)" >&2; exit 1; }
[[ -d "${REPO_ROOT}/solo" ]] || { echo "Missing ${REPO_ROOT}/solo (set REPO_ROOT)" >&2; exit 1; }
[[ -f "${CKPT}" ]] || { echo "Checkpoint not found: ${CKPT}" >&2; exit 1; }
for zip in "${required_zips[@]}"; do
  [[ -f "${DATA_ROOT}/${zip}" ]] || { echo "Missing ${DATA_ROOT}/${zip}" >&2; exit 1; }
done

CKPT=$(cd -- "$(dirname -- "${CKPT}")" && pwd -P)/$(basename -- "${CKPT}")
DATA_ROOT=$(cd -- "${DATA_ROOT}" && pwd -P)
mkdir -p -- "${OUTPUT_DIR}"
OUTPUT_DIR=$(cd -- "${OUTPUT_DIR}" && pwd -P)
if [[ -n "${IMAGE:-}" ]]; then
  [[ -f "${IMAGE}" ]] || { echo "Missing image: ${IMAGE}" >&2; exit 1; }
  IMAGE=$(cd -- "$(dirname -- "${IMAGE}")" && pwd -P)/$(basename -- "${IMAGE}")
fi

RESULTS_NAME="${DATASET}_results.txt"
if [[ -e "${OUTPUT_DIR}/${RESULTS_NAME}" && "${ALLOW_APPEND:-0}" != 1 ]]; then
  echo "${OUTPUT_DIR}/${RESULTS_NAME} exists (results are appended). Use a new OUTPUT_DIR or ALLOW_APPEND=1" >&2
  exit 1
fi

if [[ -n "${STAGE_DIR:-}" ]]; then
  mkdir -p -- "${STAGE_DIR}/${DATASET}"
  STAGE_DIR=$(cd -- "${STAGE_DIR}" && pwd -P)
  echo "Staging ${DATA_ROOT} -> ${STAGE_DIR}/${DATASET}"
  for zip in "${required_zips[@]}"; do
    if [[ ! -f "${STAGE_DIR}/${DATASET}/${zip}" ]]; then
      cp -- "${DATA_ROOT}/${zip}" "${STAGE_DIR}/${DATASET}/${zip}.partial"
      mv -- "${STAGE_DIR}/${DATASET}/${zip}.partial" "${STAGE_DIR}/${DATASET}/${zip}"
    fi
  done
  DATA_ROOT="${STAGE_DIR}/${DATASET}"
fi

RUN_NAME="${ARCH}_${METHOD}_${DATASET}_bs${BATCH_SIZE}_lr${LR}_encmul${ENC_LR_MULT}_seed${SEED}_${CKPT_PREFIX:-noprefix}"

# W&B logging only with USE_WANDB=1.
LOG_DIR=${LOG_DIR:-${TMPDIR:-${OUTPUT_DIR}}/seg_logs/${RUN_NAME}}
mkdir -p -- "${LOG_DIR}"
LOG_DIR=$(cd -- "${LOG_DIR}" && pwd -P)
logger_args=(--trainer.logger.init_args.name="${RUN_NAME}"
             --trainer.default_root_dir="${LOG_DIR}")
if [[ "${USE_WANDB}" != 1 ]]; then
  logger_args+=(--disable_wandb)
fi
# Final fine-tuned model (last step) written directly to OUTPUT_DIR.
ckpt_args=()
if [[ "${SAVE_FINETUNED_CKPT}" == true ]]; then
  ckpt_args=(--trainer.callbacks+=lightning.pytorch.callbacks.ModelCheckpoint
             --trainer.callbacks.dirpath="${OUTPUT_DIR}"
             --trainer.callbacks.filename=finetuned_last
             --trainer.callbacks.enable_version_counter=false)
fi

cmd=(
  "${PYTHON}" main.py fit
  --seed_everything="${SEED}"
  -c "${CONFIG}"
  --root="${DATA_ROOT}"
  --output_dir="${LOG_DIR}"
  --data.num_workers="${NUM_WORKERS}"
  --trainer.devices="${DEVICES}"
  --trainer.enable_checkpointing="${SAVE_FINETUNED_CKPT}"
  --model.network.solo_method="${METHOD}"
  --model.network.solo_arch="${ARCH}"
  --no_compile
  --data.batch_size="${BATCH_SIZE}"
  --trainer.accumulate_grad_batches="${ACCUMULATE_GRAD_BATCHES}"
  ${logger_args[@]+"${logger_args[@]}"}
  ${ckpt_args[@]+"${ckpt_args[@]}"}
  --model.network.ckpt_path="${CKPT}"
  --model.network.ckpt_prefix="${CKPT_PREFIX}"
  --model.save_results_txt=true
  --model.results_txt_dir="${OUTPUT_DIR}"
  --model.results_txt_name="${RESULTS_NAME}"
  --model.lr="${LR}"
  --model.lr_multiplier_encoder="${ENC_LR_MULT}"
  "$@"
)

echo "Dataset=${DATASET} arch=${ARCH} method=${METHOD} seed=${SEED} bs=${BATCH_SIZE} lr=${LR} enc_mult=${ENC_LR_MULT} workers=${NUM_WORKERS}"
echo "Checkpoint=${CKPT} (prefix='${CKPT_PREFIX}') data=${DATA_ROOT} output=${OUTPUT_DIR} image=${IMAGE:-<none>}"

cd -- "${SEG_DIR}"
if [[ -n "${IMAGE:-}" ]]; then
  # host CA certificate paths may not exist inside the container
  unset SSL_CERT_DIR SSL_CERT_FILE
  binds="${REPO_ROOT},${DATA_ROOT},$(dirname -- "${CKPT}"),${OUTPUT_DIR},${LOG_DIR}"
  # also bind the targets of a symlinked checkpoint or zip (e.g. in a Hugging Face cache)
  for file in "${CKPT}" "${required_zips[@]/#/${DATA_ROOT}/}"; do
    target_dir=$(dirname -- "$(readlink -f -- "${file}")")
    [[ ",${binds}," == *",${target_dir},"* ]] || binds+=",${target_dir}"
  done
  exec apptainer exec --nv --bind "${binds}" --pwd "${SEG_DIR}" \
    --env "PYTHONPATH=${REPO_ROOT}" "${IMAGE}" "${cmd[@]}"
else
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  exec "${cmd[@]}"
fi
