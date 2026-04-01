#!/bin/bash
set -euo pipefail


LOCAL_DATA_DIR="/home/aiscuser/dataset"
mkdir -p "${LOCAL_DATA_DIR}"

############################
# 实验列表配置
############################
MODELS=(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    "Qwen/Qwen3-4B-Thinking-2507"
)

DATASETS=(
  "data/training-data/conpress_split_shortest.jsonl"
  "data/training-data/conpress_split_shortest.jsonl"
)

OUTPUTS=(
  "model-save/R1-1.5B-ConPress-from-7B"
  "model-save/Qwen3-4B-ConPress-from-7B"
)

############################
# 串行执行
############################
NUM_EXP=${#DATASETS[@]}

for ((i=0; i<NUM_EXP; i++)); do

  echo "======================================"
  echo "HOST: $(hostname)   NODE_RANK: ${NODE_RANK}"
  echo "Starting Experiment $i"
  echo "Model:   ${MODELS[$i]}"
  echo "Dataset: ${DATASETS[$i]}"
  echo "Output:  ${OUTPUTS[$i]}"
  echo "======================================"

  mkdir -p "${OUTPUTS[$i]}"

  ############################
  # 1️⃣ rsync dataset 到 /home/aiscuser/dataset
  ############################
  SRC_DATASET="${DATASETS[$i]}"
  BASENAME=$(basename "${SRC_DATASET}")
  LOCAL_DATASET="${LOCAL_DATA_DIR}/${BASENAME}"

  echo "[${HOSTNAME}] Rsync dataset -> ${LOCAL_DATASET}"
  rsync -a --inplace --info=progress2 "${SRC_DATASET}" "${LOCAL_DATASET}"

  echo "[${HOSTNAME}] Local dataset ready:"
  ls -lh "${LOCAL_DATASET}"

  ############################
  # 2️⃣ 使用本地路径训练
  ############################
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  NPROC_PER_NODE=8 \
  swift sft \
      --model "${MODELS[$i]}" \
      --train_type full \
      --dataset "${LOCAL_DATASET}" \
      --torch_dtype bfloat16 \
      --num_train_epochs 3 \
      --attn_impl flash_attn \
      --per_device_train_batch_size 1 \
      --learning_rate 2e-5 \
      --gradient_accumulation_steps 8 \
      --save_total_limit 3 \
      --logging_steps 5 \
      --save_only_model true \
      --max_length 32768 \
      --deepspeed zero2 \
      --use_hf true \
      --output_dir "${OUTPUTS[$i]}" \
      --system 'Please reason step by step, and put your answer within \\boxed{{}}.' \
      --warmup_ratio 0.05 \
      --dataloader_num_workers 64

  echo "Experiment $i finished"
  echo ""

done

echo "All experiments completed."