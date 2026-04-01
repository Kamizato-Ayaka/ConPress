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
PROMPT_TYPE="${2:-deepseek-r1-distill-without-thinking}"

SPLIT="test"
NUM_TEST_SAMPLE=-1
SEED=42
TEMPERATURE=0.6
TOP_P=0.95
START=0
END=-1

# 6 datasets
DATASETS=(
  "math500"
  "aime25"
  "aime24"
  "gsm8k"
  "olympiadbench"
  "amc23"
)

# datasets that need n_sampling=8
DATASETS_SAMPLE8=(
  "aime24"
  "aime25"
  "amc23"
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
OUTPUT_ROOT="./eval_results/${SAVE_NAME}-NOTHINKING"
mkdir -p "${OUTPUT_ROOT}"

# 检测空闲 GPU 列表（显存占用小于 1000 MiB 视为可用）
get_free_gpus() {
  local mem_threshold=1000
  local free_gpus=()

  # 通过 nvidia-smi 获取真实物理 GPU 的 ID 和显存占用
  while IFS=',' read -r idx mem; do
    idx="${idx// /}"
    mem="${mem// /}"
    if [[ "${mem}" -lt "${mem_threshold}" ]]; then
      free_gpus+=("${idx}")
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

  # 如果用户在外层限制了 CUDA_VISIBLE_DEVICES，则取交集
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    local final_gpus=()
    IFS=',' read -r -a allowed_gpus <<< "${CUDA_VISIBLE_DEVICES}"
    for fg in "${free_gpus[@]}"; do
      for ag in "${allowed_gpus[@]}"; do
        if [[ "${fg}" == "${ag}" ]]; then
          final_gpus+=("${fg}")
          break
        fi
      done
    done
    echo "${final_gpus[@]}"
  else
    echo "${free_gpus[@]}"
  fi
}

# 获取可用的空闲 GPU 数组
FREE_GPUS=($(get_free_gpus))
NUM_FREE_GPUS="${#FREE_GPUS[@]}"
NUM_DATASETS="${#DATASETS[@]}"

# 动态判断需要的 GPU 数量
if [[ "${NUM_FREE_GPUS}" -lt "${NUM_DATASETS}" ]]; then
  echo "Error: need at least ${NUM_DATASETS} free GPUs, but only found ${NUM_FREE_GPUS}."
  echo "Available Free GPUs: ${FREE_GPUS[*]:-None}"
  exit 1
fi

echo "Found sufficient free GPUs: ${FREE_GPUS[*]}"

pids=()

for idx in "${!DATASETS[@]}"; do
  DATA_NAME="${DATASETS[$idx]}"
  # 优先分配检测到的空闲 GPU
  GPU_ID="${FREE_GPUS[$idx]}"

  if contains_element "${DATA_NAME}" "${DATASETS_SAMPLE8[@]}"; then
    N_SAMPLING=8
  else
    N_SAMPLING=1
  fi

  DATA_OUTPUT_DIR="${OUTPUT_ROOT}/${DATA_NAME}"
  mkdir -p "${DATA_OUTPUT_DIR}"

  echo "Starting evaluation for ${DATA_NAME} on Free GPU ${GPU_ID}..."

  (
    export TOKENIZERS_PARALLELISM=false
    # 将子进程绑定到选定的空闲 GPU
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"

    # 2. 增加 --apply_chat_template 并且不重定向日志 (移除 > stdout.log 2>&1)
    python3 -u math_eval.py \
      --model_name_or_path "${MODEL_NAME_OR_PATH}" \
      --data_name "${DATA_NAME}" \
      --output_dir "${DATA_OUTPUT_DIR}" \
      --split "${SPLIT}" \
      --prompt_type "${PROMPT_TYPE}" \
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