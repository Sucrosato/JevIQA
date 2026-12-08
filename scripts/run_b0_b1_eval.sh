#!/usr/bin/env bash
set -euo pipefail

# Strict isolation inside /data/langqingqian/scrst
export HOME=/data/langqingqian/scrst/.cache/home
export XDG_CACHE_HOME=/data/langqingqian/scrst/.cache
export HF_HOME=/data/langqingqian/scrst/.cache/huggingface
export TORCH_HOME=/data/langqingqian/scrst/.cache/torch
export TRITON_CACHE_DIR=/data/langqingqian/scrst/.cache/triton
export TMPDIR=/data/langqingqian/scrst/.cache/tmp

GPUS="${CUDA_VISIBLE_DEVICES:-2,3,4,5}"
export CUDA_VISIBLE_DEVICES="$GPUS"
NPROC=$(echo "$GPUS" | awk -F, '{print NF}')

TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODELS="/data/langqingqian/scrst/data/models"

echo "=== Running B0 (Qwen3.5-4B Zero-shot) on GPUs=$GPUS (nproc=$NPROC) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29511 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name "B0_qwen35_4b_zs" \
  --model-path "$MODELS/Qwen3.5-4B" \
  --batch-size 1

echo "=== Running B1 (SingVL_S1_4B Zero-shot native score) on GPUs=$GPUS (nproc=$NPROC) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29512 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name "B1_singvl_s1_4b_zs" \
  --model-path "$MODELS/SingVL_S1_4B" \
  --batch-size 1

if [ "${RUN_B0_PRIME:-0}" = "1" ]; then
  echo "=== Running B0' (Qwen2.5-VL-7B-Instruct Zero-shot) on GPUs=$GPUS (nproc=$NPROC) ==="
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29513 \
    "$ROOT/src/eval_iqa.py" \
    --exp-name "B0p_qwen25vl_7b_zs" \
    --model-path "/data/langqingqian/flow/Qwen2.5-VL-7B-Instruct" \
    --batch-size 1
fi
