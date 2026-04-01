#!/usr/bin/env bash
set -euo pipefail
# 注释掉 set -x 避免打出过多执行命令本身的信息，让屏幕输出更纯粹
# set -x

# Usage:
#   bash run_math_eval_parallel.sh /path/to/model_or_ckpt [prompt_type]
#
# Example:
#   bash run_math_eval_parallel.sh /mnt/models/my_model
#   bash run_math_eval_parallel.sh /mnt/exp/foo/bar/checkpoint-1000 clear

MODEL_NAME_OR_PATH="${1:?Please provide model_name_or_path}"
PROMPT_TYPE="${2:-deepseek-r1-distill}"

SPLIT="test"
NUM_TEST_SAMPLE=-1
SEED=42
TEMPERATURE=0.6
TOP_P=0.95
START=0
END=-1

# 6 datasets
DATASETS=(
  "math500-N2-aux"
  "math500-N3-aux"
  "aime25-N2-aux"
  "aime25-N3-aux"
  "gsm8k-N2-aux"
  "gsm8k-N3-aux"
  "amc23-N2-aux"
  "amc23-N3-aux"
)

# datasets that need n_sampling=8
DATASETS_SAMPLE8=(
  "aime25-N2-aux"
  "aime25-N3-aux"
  "amc23-N2-aux"
  "amc23-N3-aux"
)

contains_element() {
  local match="$1"
  shift
  local x
  for x in "$@"; do
    if [[ "$x" == "$match" ]]; then
      return 0
    fi
  done
  return 1
}

get_save_name() {
  local model_path="$1"
  local base_name
  base_name="$(basename "$model_path")"

  if [[ "$base_name" == *checkpoint* ]]; then
    basename "$(dirname "$(dirname "$model_path")")"
  else
    basename "$model_path"
  fi
}

SAVE_NAME="$(get_save_name "$MODEL_NAME_OR_PATH")"
OUTPUT_ROOT="./eval_results/${SAVE_NAME}"
mkdir -p "${OUTPUT_ROOT}"

# Detect GPU count from CUDA_VISIBLE_DEVICES if set, otherwise from nvidia-smi
detect_gpu_count() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a gpu_list <<< "${CUDA_VISIBLE_DEVICES}"
    echo "${#gpu_list[@]}"
  else
    nvidia-smi --query-gpu=index --format=csv,noheader | wc -l
  fi
}

GPU_COUNT="$(detect_gpu_count)"
NUM_DATASETS="${#DATASETS[@]}"

# 动态判断需要的 GPU 数量
if [[ "${GPU_COUNT}" -lt "${NUM_DATASETS}" ]]; then
  echo "Error: need at least ${NUM_DATASETS} visible GPUs, but got ${GPU_COUNT}."
  echo "Visible CUDA devices: ${CUDA_VISIBLE_DEVICES:-<all system GPUs>}"
  exit 1
fi

pids=()

for idx in "${!DATASETS[@]}"; do
  DATA_NAME="${DATASETS[$idx]}"
  GPU_ID="${idx}"

  if contains_element "${DATA_NAME}" "${DATASETS_SAMPLE8[@]}"; then
    N_SAMPLING=8
  else
    N_SAMPLING=1
  fi

  DATA_OUTPUT_DIR="${OUTPUT_ROOT}/${DATA_NAME}"
  mkdir -p "${DATA_OUTPUT_DIR}"

  echo "Starting evaluation for ${DATA_NAME} on GPU ${GPU_ID}..."

  (
    export TOKENIZERS_PARALLELISM=false
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"

    # 2. 增加 --apply_chat_template 并且不重定向日志 (移除 > stdout.log 2>&1)
    python3 -u math_eval.py \
      --model_name_or_path "${MODEL_NAME_OR_PATH}" \
      --data_name "${DATA_NAME}" \
      --output_dir "${DATA_OUTPUT_DIR}" \
      --split "${SPLIT}" \
      --prompt_type "${PROMPT_TYPE}" \
      --max_tokens_per_call 32768 \
      --num_test_sample "${NUM_TEST_SAMPLE}" \
      --seed "${SEED}" \
      --temperature "${TEMPERATURE}" \
      --n_sampling "${N_SAMPLING}" \
      --top_p "${TOP_P}" \
      --start "${START}" \
      --end "${END}" \
      --use_vllm \
      --save_outputs \
      --overwrite
  ) &

  pids+=("$!")
done

# wait all
fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    fail=1
  fi
done

if [[ "${fail}" -ne 0 ]]; then
  echo "Some jobs failed. Check the terminal output above for errors."
  exit 1
fi

echo "All evaluations finished successfully."
echo "Outputs saved to: ${OUTPUT_ROOT}"