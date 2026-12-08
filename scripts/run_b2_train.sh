#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/run_b2_train.sh [B2|B3] [CUDA_VISIBLE_DEVICES]
EXP="${1:-B2}"
GPUS="${2:-${CUDA_VISIBLE_DEVICES:-2,3,4,5}}"

export HOME=/data/langqingqian/scrst/.cache/home
export XDG_CACHE_HOME=/data/langqingqian/scrst/.cache
export HF_HOME=/data/langqingqian/scrst/.cache/huggingface
export TORCH_HOME=/data/langqingqian/scrst/.cache/torch
export TRITON_CACHE_DIR=/data/langqingqian/scrst/.cache/triton
export TMPDIR=/data/langqingqian/scrst/.cache/tmp
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0
export CUDA_VISIBLE_DEVICES="$GPUS"

NPROC=$(echo "$GPUS" | awk -F, '{print NF}')
# Keep global batch size ~32-36 (per_device_bs=2): 6 GPUs -> accum=3 (36), 4 GPUs -> accum=4 (32)
if [ "$NPROC" -ge 6 ]; then
  GRAD_ACCUM=3
elif [ "$NPROC" -eq 4 ]; then
  GRAD_ACCUM=4
else
  GRAD_ACCUM=$(( (36 + 2 * NPROC - 1) / (2 * NPROC) ))
fi

TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODELS="/data/langqingqian/scrst/data/models"

if [ "$EXP" = "B2" ]; then
  EXP_NAME="B2_qwen35_4b_lora_koniq"
  MODEL_PATH="$MODELS/Qwen3.5-4B"
  PORT=29522
elif [ "$EXP" = "B3" ]; then
  EXP_NAME="B3_singvl_s1_4b_lora_koniq"
  MODEL_PATH="$MODELS/SingVL_S1_4B"
  PORT=29523
else
  echo "Unknown EXP=$EXP (expected B2 or B3)" >&2
  exit 1
fi

echo "=== Training $EXP_NAME on GPUs=$GPUS (nproc=$NPROC, grad_accum=$GRAD_ACCUM) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$PORT" \
  "$ROOT/src/train_lora.py" \
  --exp-name "$EXP_NAME" \
  --model-path "$MODEL_PATH" \
  --per-device-batch-size 2 \
  --grad-accum-steps "$GRAD_ACCUM"

echo "=== Full Multi-Dataset Evaluation for $EXP_NAME (best_lora) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$((PORT + 10))" \
  "$ROOT/src/eval_iqa.py" \
  --exp-name "$EXP_NAME" \
  --model-path "$MODEL_PATH" \
  --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
  --merge-lora \
  --batch-size 1
