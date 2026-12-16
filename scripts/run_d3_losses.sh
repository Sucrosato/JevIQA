#!/usr/bin/env bash
set -euo pipefail

# Direction 3 (Ordinal EMD + Variance-Aware Thurstone Fidelity + PLCC + Order-Aug) Launcher
# Usage: bash scripts/run_d3_losses.sh [D3-V1|D3-S1] [GPUS] [EPOCHS] [BS_PER_GPU]
MODE="${1:?Specify MODE: D3-V1|D3-S1}"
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
MODELS="/data/langqingqian/scrst/data/models"

case "$MODE" in
  D3-V1)
    EXP_NAME="D3_V1_qwen35_emd_fid_plcc_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29801 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --lambda-emd 1.0 --lambda-fid 0.5 --lambda-plcc 0.25

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29811 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --batch-size 1
    ;;

  D3-S1)
    EXP_NAME="D3_S1_singvl_emd_fid_plcc_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29802 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --anchor-logits-path "$ROOT/outputs/anchor_logits/singvl_s1_4b_koniq7k.pt" \
      --lambda-anchor-kl 0.10 --lambda-l2sp 1e-4 \
      --lambda-emd 1.0 --lambda-fid 0.5 --lambda-plcc 0.25

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29812 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --batch-size 1

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29813 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "${EXP_NAME}_wise0p50" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --weight-alpha 0.50 --batch-size 1
    ;;

  D3-S2)
    EXP_NAME="D3_S2_singvl_best_synthesis_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29803 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --anchor-logits-path "$ROOT/outputs/anchor_logits/singvl_s1_4b_koniq7k.pt" \
      --lambda-anchor-kl 0.20 --lambda-l2sp 1e-4 \
      --lambda-emd 0.5 --lambda-fid 0.5 --lambda-plcc 0.0

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29814 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --batch-size 1

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29815 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "${EXP_NAME}_wise0p50" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --weight-alpha 0.50 --batch-size 1
    ;;

  D3-V2)
    EXP_NAME="D3_V2_qwen35_best_synthesis_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29804 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --epochs "$EPOCHS" --per-device-batch-size "$BS" --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --anchor-logits-path "$ROOT/outputs/anchor_logits/qwen35_4b_koniq7k.pt" \
      --lambda-anchor-kl 0.20 --lambda-l2sp 1e-4 \
      --lambda-emd 0.5 --lambda-fid 0.5 --lambda-plcc 0.0

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29816 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --batch-size 1
    ;;

  *)
    echo "Unknown MODE=$MODE" >&2
    exit 1
    ;;
esac
