#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the trained model directory}"
EVAL_DATA_PATH="${EVAL_DATA_PATH:?Set EVAL_DATA_PATH to the benchmark dataset directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to the evaluation output directory}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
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
if [[ ! -d "${EVAL_DATA_PATH}" ]]; then
  echo "Benchmark dataset directory does not exist: ${EVAL_DATA_PATH}" >&2
  exit 2
fi
EVAL_DATA_PATH="$(realpath "${EVAL_DATA_PATH}")"
if [[ -d "${MODEL_PATH}" ]]; then
  MODEL_PATH="$(realpath "${MODEL_PATH}")"
fi
if [[ -d "${TOKENIZER_PATH}" ]]; then
  TOKENIZER_PATH="$(realpath "${TOKENIZER_PATH}")"
fi
read -r -a selected_datasets <<< "${DATASETS:-boolq piqa social_i_qa ARC-Challenge ARC-Easy openbookqa hellaswag winogrande}"
launcher_args=()
if [[ "${#selected_gpus[@]}" -gt 1 ]]; then
  launcher_args+=(--multi_gpu)
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(realpath "${OUTPUT_ROOT}")"
cd "${REPO_ROOT}"
exec "${ACCELERATE_BIN:-accelerate}" launch "${launcher_args[@]}" \
  --main_process_port "${MASTER_PORT:-29501}" \
  --num_processes "${NUM_PROCESSES}" --gpu_ids "${GPU_IDS}" \
  "${REPO_ROOT}/evaluation/run_commonsense_parallel.py" \
  --model_name_or_path "${MODEL_PATH}" --tokenizer_path "${TOKENIZER_PATH}" \
  --data_path "${EVAL_DATA_PATH}" --output_dir "${OUTPUT_ROOT}" \
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-4}" \
  --seed "${SEED:-1234}" --dtype "${PRECISION:-bf16}" \
  --datasets "${selected_datasets[@]}" "$@"
