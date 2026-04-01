#!/usr/bin/env bash
set -euo pipefail

# =========================================================================
# 1. 实验核心配置区 (Configuration)
# =========================================================================
# 模型路径
MODELS=(
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
  "../model-save/R1-7B-ConPress/v1-20260329-144848/checkpoint-321"
)

# 数据集 (由于我们专注推理，这里只跑单次采样的基准和高阶测试)
DATASETS=(
  "math500"
  "gsm8k"
)

# 针对 Reasoning Model 精心设计的参数组: "Temperature Top_p"
PARAMS=(
  "0.0 0.95"  # 无发散基准
  "0.3 0.95"  # 低发散
  "0.6 0.95"  # 推荐发散 (Sweet Spot)
  "0.9 0.95"  # 高发散
  "0.6 0.90"  # 严格截断
  "0.6 1.00"  # 无截断
)

PROMPT_TYPE="deepseek-r1-distill"
SPLIT="test"
TOTAL_GPUS=8

# =========================================================================
# 2. 辅助函数 (Helper Functions)
# =========================================================================
get_save_name() {
  local model_path="$1"
  local base_name="$(basename "$model_path")"
  
  # 如果是 checkpoint，则向上取两层目录名，使命名更清晰 (例如 R1-7B-ConPress)
  if [[ "$base_name" == *checkpoint* ]]; then
    echo "$(basename "$(dirname "$(dirname "$model_path")")")_${base_name}"
  else
    echo "$base_name"
  fi
}

# =========================================================================
# 3. 构建扁平化任务队列 (Build Task Queue)
# =========================================================================
TASKS=()
for model in "${MODELS[@]}"; do
  for param in "${PARAMS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      # 用管道符 "|" 拼接任务信息
      TASKS+=("$model|$param|$dataset")
    done
  done
done

echo "🚀 共计生成 ${#TASKS[@]} 个评测任务。准备在 $TOTAL_GPUS 张显卡上动态调度..."
echo "================================================================="

# =========================================================================
# 4. 动态多卡并行调度器 (Dynamic GPU Scheduler)
# =========================================================================
# 字典：记录每张 GPU 上正在运行的进程 PID
declare -A GPU_PIDS
for ((g=0; g<TOTAL_GPUS; g++)); do
  GPU_PIDS[$g]=""
done

# 遍历并派发所有任务
for task in "${TASKS[@]}"; do
  # 解析当前任务的参数
  IFS='|' read -r MODEL_PATH PARAM DATA_NAME <<< "$task"
  read -r TEMP TOP_P <<< "$PARAM"

  SAVE_NAME="$(get_save_name "$MODEL_PATH")"
  OUTPUT_DIR="./eval_results/${SAVE_NAME}/T${TEMP}_P${TOP_P}/${DATA_NAME}"
  mkdir -p "$OUTPUT_DIR"

  # 寻找空闲的 GPU (0 到 7)
  ASSIGNED_GPU=-1
  while [[ $ASSIGNED_GPU -eq -1 ]]; do
    for ((g=0; g<TOTAL_GPUS; g++)); do
      pid="${GPU_PIDS[$g]}"
      # 如果记录的 PID 为空，或者该 PID 的进程已经运行完毕 (kill -0 测试失败)
      if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        ASSIGNED_GPU=$g
        break
      fi
    done

    # 如果当前 8 张卡都在忙，主进程休眠 5 秒后再次轮询
    if [[ $ASSIGNED_GPU -eq -1 ]]; then
      sleep 5
    fi
  done

  echo "[$(date +'%H:%M:%S')] 🎯 GPU $ASSIGNED_GPU 接单 -> 模型: ${SAVE_NAME} | 数据集: $DATA_NAME | T=$TEMP P=$TOP_P"

  # 在分配好的空闲 GPU 上后台运行该任务
  (
    export CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU"
    export TOKENIZERS_PARALLELISM=false

    LOG_FILE="${OUTPUT_DIR}/eval.log"
    echo "Logs redirecting to: $LOG_FILE"

    python3 -u math_eval.py \
      --model_name_or_path "${MODEL_PATH}" \
      --data_name "${DATA_NAME}" \
      --output_dir "${OUTPUT_DIR}" \
      --split "${SPLIT}" \
      --prompt_type "${PROMPT_TYPE}" \
      --num_test_sample -1 \
      --seed 42 \
      --temperature "${TEMP}" \
      --n_sampling 1 \
      --top_p "${TOP_P}" \
      --start 0 \
      --end -1 \
      --use_vllm \
      --save_outputs \
      --overwrite > "$LOG_FILE" 2>&1
  ) &

  # 将新派发任务的 PID 注册到这张 GPU 上
  GPU_PIDS[$ASSIGNED_GPU]=$!
  
  # 【重要】错峰启动：休眠 10 秒再派发下一个任务。
  # vLLM 初始化时会产生巨大的磁盘 I/O 吞吐和 CPU 内存峰值。
  # 错开 10 秒可以完美避免多模型并发加载导致的卡死或内存 OOM。
  sleep 10
done

echo "================================================================="
echo "⏳ 所有 ${#TASKS[@]} 个任务均已派发完毕，调度器正在等待最后一批任务收尾..."
wait

echo "🎉 大功告成！所有任务已在 8 张卡上执行完毕！"