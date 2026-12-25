#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a model directory or Hugging Face identifier}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:?Set TRAIN_DATA_PATH to the training JSON file}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to the output directory}"
GPU_IDS="${GPU_IDS:-0,1}"
IFS=',' read -r -a selected_gpus <<< "${GPU_IDS}"
NUM_PROCESSES="${NUM_PROCESSES:-${#selected_gpus[@]}}"
if [[ "${NUM_PROCESSES}" != "${#selected_gpus[@]}" ]]; then
  echo "NUM_PROCESSES must match the number of GPU_IDS." >&2
  exit 2
fi
for gpu_id in "${selected_gpus[@]}"; do
  if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]]; then
    echo "GPU_IDS must be comma-separated local GPU indices." >&2
    exit 2
  fi
done
if [[ ! -f "${TRAIN_DATA_PATH}" ]]; then
  echo "Training JSON does not exist: ${TRAIN_DATA_PATH}" >&2
  exit 2
fi
TRAIN_DATA_PATH="$(realpath "${TRAIN_DATA_PATH}")"
if [[ -d "${MODEL_PATH}" ]]; then
  MODEL_PATH="$(realpath "${MODEL_PATH}")"
fi

CPU_THREADS="${CPU_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${CPU_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${CPU_THREADS}}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

optional_args=()
case "${OFFLOAD:-0}" in
  0) ;;
  1) optional_args+=(--offload) ;;
  *) echo "OFFLOAD must be 0 or 1." >&2; exit 2 ;;
esac
case "${ENABLE_SWANLAB:-0}" in
  0) ;;
  1) optional_args+=(--enable_tensorboard) ;;
  *) echo "ENABLE_SWANLAB must be 0 or 1." >&2; exit 2 ;;
esac

mkdir -p "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(realpath "${OUTPUT_ROOT}")"
cd "${REPO_ROOT}"
exec "${DEEPSPEED_BIN:-deepspeed}" \
  --include="localhost:${GPU_IDS}" --master_port "${MASTER_PORT:-29500}" \
  "${REPO_ROOT}/train_optimized.py" --cpu_threads "${CPU_THREADS}" \
  --model_name_or_path "${MODEL_PATH}" --data_path "${TRAIN_DATA_PATH}" \
  --output_dir "${OUTPUT_ROOT}" --deepspeed \
  --per_device_ft_batch_size "${BATCH_SIZE:-8}" \
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-8}" \
  --max_seq_len "${MAX_SEQ_LEN:-256}" --dtype "${PRECISION:-bf16}" \
  --num_ft_epochs "${EPOCHS:-3}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
  --seed "${SEED:-1234}" --zero_stage "${ZERO_STAGE:-2}" \
  --ft_learning_rate "${LR:-2e-4}" --sparse_learning_rate "${LR:-2e-4}" \
  --lr_warmup_steps "${LR_WARMUP_STEPS:-100}" --sparse_lr_warmup_steps 0 \
  --full_ft_steps "${WARMUP_STEPS:-100}" \
  --num_attention_channel "${PARAMETER_RATIO:-0.0084}" \
  --svd_energy_eta "${SVD_ENERGY_ETA:-0.90}" --svd_max_rank "${SVD_MAX_RANK:-64}" \
  --svd_target_layer_start 0 --svd_fullspace_global_utility loss_aware \
  --svd_fullspace_global_energy_beta "${ENERGY_BETA:-0.5}" \
  --svd_warmup_weight_mode "${WARMUP_WEIGHT_MODE:-retain_warmup}" \
  --svd_fullspace_calibration_num_samples "${CALIBRATION_SAMPLES:-256}" \
  --svd_fullspace_calibration_sampling uniform \
  --svd_fullspace_cache_dtype fp32 --svd_fullspace_cache_mode memory \
  --svd_fullspace_cache_chunk_tokens "${CACHE_CHUNK_TOKENS:-4096}" \
  --svd_fullspace_ridge_relative "${RIDGE_RELATIVE:-1e-4}" \
  --svd_fullspace_variance_floor_relative 1e-10 \
  --eval_set_ratio "${EVAL_SET_SIZE:-120}" --eval_step "${EVAL_STEP:-1000000000000}" \
  --save_interval -1 "${optional_args[@]}" "$@"
