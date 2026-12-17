#!/usr/bin/env bash
set -euo pipefail

# Q-Align (ICML 2024) & DeQA-Score (CVPR 2025) on Qwen3.5-4B (faithful original paper recipes)
# Usage: bash scripts/run_qalign_deqa.sh [ZS|QALIGN|DEQA|ALL] [GPUS] [EPOCHS] [BS_PER_GPU]
MODE="${1:?Specify MODE: ZS|QALIGN|DEQA|ALL}"
GPUS="${2:-${CUDA_VISIBLE_DEVICES:-2,5}}"
EPOCHS="${3:-3}"
BS="${4:-4}"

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
GRAD_ACCUM=$(( (32 + BS * NPROC - 1) / (BS * NPROC) ))

TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODEL="/data/langqingqian/scrst/data/models/Qwen3.5-4B"

run_zs() {
  local EXP_NAME="QA_ZS_qwen35_4b"
  mkdir -p "$ROOT/outputs/$EXP_NAME"
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29901 \
    "$ROOT/src/eval_qalign_deqa.py" \
    --exp-name "$EXP_NAME" \
    --model-path "$MODEL" \
    --batch-size 1
}

run_qalign() {
  local EXP_NAME="QA_qalign_qwen35_koniq_e${EPOCHS}"
  mkdir -p "$ROOT/outputs/$EXP_NAME"
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29902 \
    "$ROOT/src/train_qalign_deqa.py" \
    --exp-name "$EXP_NAME" \
    --mode qalign \
    --model-path "$MODEL" \
    --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
    --unfreeze-projector --lr 1e-4 --vision-lr 2e-5

  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29912 \
    "$ROOT/src/eval_qalign_deqa.py" \
    --exp-name "$EXP_NAME" \
    --model-path "$MODEL" \
    --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
    --merge-lora --batch-size 1
}

run_deqa() {
  local EXP_NAME="QA_deqa_qwen35_koniq_e${EPOCHS}"
  mkdir -p "$ROOT/outputs/$EXP_NAME"
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29903 \
    "$ROOT/src/train_qalign_deqa.py" \
    --exp-name "$EXP_NAME" \
    --mode deqa \
    --model-path "$MODEL" \
    --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
    --unfreeze-projector --lr 1e-4 --vision-lr 2e-5 \
    --lambda-kl 1.0 --lambda-fid 1.0

  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29913 \
    "$ROOT/src/eval_qalign_deqa.py" \
    --exp-name "$EXP_NAME" \
    --model-path "$MODEL" \
    --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
    --merge-lora --batch-size 1
}

case "$MODE" in
  ZS) run_zs ;;
  QALIGN) run_qalign ;;
  DEQA) run_deqa ;;
  ALL)
    run_zs
    run_qalign
    run_deqa
    ;;
  *)
    echo "Unknown MODE=$MODE" >&2
    exit 1
    ;;
esac
