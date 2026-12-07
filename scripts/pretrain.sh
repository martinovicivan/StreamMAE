#!/usr/bin/env bash
# Pretrain one configuration, by default inside an Apptainer image.
#
# Usage:
#   CONFIG=streammae/vit_small_wt_london bash scripts/pretrain.sh [hydra overrides...]
#
# Environment:
#   CONFIG          config name below configs/pretrain (required)
#   IMAGE           Apptainer .sif (required unless NO_CONTAINER=1)
#   NO_CONTAINER=1  run with the current python instead of Apptainer
#   Training frames, one of:
#   LMDB_SRC_DIR    one <video>.lmdb per video. The config's videos are copied
#                   to $STAGE_DIR/lmdbs
#   FRAMES_TAR_DIR  one <video>.tar of JPEG frames per video (each holds one <video>/
#                   folder), unpacked to $STAGE_DIR/wt_frames
#                   (data.videoframe_backend=image_folder)
#   WT_DATA_DIR     already staged frames (set data.videoframe_backend if needed)
#   IN1K_TRAIN_DIR  ImageNet-1K train/ folder, only for extra/mae_iid_in1k_*
#   kNN probe, one of (unless offline_knn.enabled=false):
#   IN100_TAR       ImageNet-100 tar, unpacked to $STAGE_DIR/imagenet100
#   IN100_DIR       ImageNet-100 folder with train/ and val/
#   STAGE_DIR       local scratch for staged data (default: $TMPDIR/data or /tmp/data)
#   CKPT_DIR        checkpoint directory (default: <repo>/trained_models)
set -euo pipefail

# make the given paths absolute (the script changes into the repository later)
for var in IMAGE STAGE_DIR CKPT_DIR LMDB_SRC_DIR FRAMES_TAR_DIR WT_DATA_DIR IN1K_TRAIN_DIR IN100_TAR IN100_DIR; do
  if [[ -n "${!var:-}" && "${!var}" != /* ]]; then
    printf -v "${var}" "%s/%s" "${PWD}" "${!var}"
  fi
done

: "${CONFIG:?Set CONFIG, e.g. streammae/vit_small_wt_london}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config_file="${repo_root}/configs/pretrain/${CONFIG}.yaml"
[[ -f "${config_file}" ]] || { echo "Missing config ${config_file}" >&2; exit 1; }

# check the arguments before staging any data
if [[ "${NO_CONTAINER:-0}" != 1 ]]; then
  : "${IMAGE:?Set IMAGE to an apptainer .sif (or NO_CONTAINER=1)}"
  [[ -f "${IMAGE}" ]] || { echo "Missing image: ${IMAGE}" >&2; exit 1; }
fi
if [[ -z "${IN100_DIR:-}" && -z "${IN100_TAR:-}" && " $* " != *" offline_knn.enabled=false "* \
      && " $* " != *" offline_knn.bank_dir="* ]]; then
  echo "Set IN100_TAR or IN100_DIR for the kNN probe (or pass offline_knn.enabled=false)" >&2
  exit 1
fi

STAGE_DIR="${STAGE_DIR:-${TMPDIR:-/tmp}/data}"
export CKPT_DIR="${CKPT_DIR:-${repo_root}/trained_models}"
mkdir -p "${STAGE_DIR}" "${CKPT_DIR}"

extra_overrides=()
binds="${repo_root},${STAGE_DIR},${CKPT_DIR}"
envs="CKPT_DIR=${CKPT_DIR}"
if grep -q '^  videoframe_cities: null' "${config_file}"; then
  # ImageNet-1K i.i.d. run: frames come from IN1K_TRAIN_DIR, nothing to stage
  : "${IN1K_TRAIN_DIR:?Set IN1K_TRAIN_DIR to the ImageNet-1K train/ folder}"
  binds+=",${IN1K_TRAIN_DIR}"
  envs+=",IN1K_TRAIN_DIR=${IN1K_TRAIN_DIR}"
  videos=()
else
  # Videos to stage: a command-line data.videoframe_cities=[a,b] override, the
  # config's inline list, or the config's cities file (default: WT London).
  videos=()
  for arg in "$@"; do
    if [[ "${arg}" == data.videoframe_cities=* ]]; then
      IFS=, read -r -a videos <<< "$(tr -d '[] "'"'" <<< "${arg#*=}")"
    fi
  done
  if [[ ${#videos[@]} -eq 0 ]]; then
    inline="$(sed -n 's/^  videoframe_cities: \[\(.*\)\] *$/\1/p' "${config_file}" | head -n1)"
    if [[ -n "${inline}" ]]; then
      IFS=, read -r -a videos <<< "$(tr -d ' "'"'" <<< "${inline}")"
    else
      cities_name="$(sed -n 's#^  - /cities/\(.*\)$#\1#p' "${config_file}" | head -n1)"
      cities_file="${repo_root}/configs/pretrain/cities/${cities_name:-wt_london}.yaml"
      mapfile -t videos < <(sed -n 's/^  - \([^ ]*\) *$/\1/p' "${cities_file}")
    fi
  fi
  [[ ${#videos[@]} -gt 0 ]] || { echo "No videos found for ${CONFIG}" >&2; exit 1; }
fi

if [[ ${#videos[@]} -eq 0 ]]; then
  :
elif [[ -n "${LMDB_SRC_DIR:-}" ]]; then
  export WT_DATA_DIR="${STAGE_DIR}/lmdbs"
  mkdir -p "${WT_DATA_DIR}"
  for video in "${videos[@]}"; do
    if [[ ! -f "${WT_DATA_DIR}/.${video}.ready" ]]; then
      echo "Staging ${video}.lmdb"
      cp -RL "${LMDB_SRC_DIR}/${video}.lmdb" "${WT_DATA_DIR}/"
      touch "${WT_DATA_DIR}/.${video}.ready"
    fi
  done
  extra_overrides+=(data.videoframe_backend=lmdb)
elif [[ -n "${FRAMES_TAR_DIR:-}" ]]; then
  export WT_DATA_DIR="${STAGE_DIR}/wt_frames"
  mkdir -p "${WT_DATA_DIR}"
  for video in "${videos[@]}"; do
    if [[ ! -f "${WT_DATA_DIR}/.${video}.ready" ]]; then
      echo "Staging ${video}.tar"
      tar -xf "${FRAMES_TAR_DIR}/${video}.tar" -C "${WT_DATA_DIR}"
      touch "${WT_DATA_DIR}/.${video}.ready"
    fi
  done
  extra_overrides+=(data.videoframe_backend=image_folder)
fi
if [[ ${#videos[@]} -gt 0 ]]; then
  : "${WT_DATA_DIR:?Set LMDB_SRC_DIR, FRAMES_TAR_DIR or WT_DATA_DIR}"
  binds+=",${WT_DATA_DIR}"
  envs+=",WT_DATA_DIR=${WT_DATA_DIR}"
fi

if [[ -n "${IN100_TAR:-}" ]]; then
  in100_stage="${STAGE_DIR}/imagenet100"
  if [[ ! -f "${in100_stage}/.ready" ]]; then
    echo "Staging ImageNet-100"
    mkdir -p "${in100_stage}"
    tar -xf "${IN100_TAR}" -C "${in100_stage}"
    touch "${in100_stage}/.ready"
  fi
  # train/ and val/ are at the root of the tar or inside one top-level folder
  in100_train="$(find "${in100_stage}" -maxdepth 2 -type d -name train -print -quit)"
  [[ -n "${in100_train}" ]] || { echo "No train/ folder in ${IN100_TAR}" >&2; exit 1; }
  export IN100_DIR="$(dirname "${in100_train}")"
fi

cmd=(python main_pretrain.py --config-path configs/pretrain --config-name "${CONFIG}"
     ${extra_overrides[@]+"${extra_overrides[@]}"} "$@")
cd "${repo_root}"
echo "Running: ${cmd[*]}"
if [[ "${NO_CONTAINER:-0}" == 1 ]]; then
  exec "${cmd[@]}"
fi
# an empty IN100_DIR would override the config default with "", so pass it only when set
if [[ -n "${IN100_DIR:-}" ]]; then
  binds+=",${IN100_DIR}"
  envs+=",IN100_DIR=${IN100_DIR}"
fi
exec apptainer exec --nv --bind "${binds}" --env "${envs}" \
  --pwd "${repo_root}" "${IMAGE}" "${cmd[@]}"
