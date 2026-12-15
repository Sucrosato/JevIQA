#!/usr/bin/env bash
set -euo pipefail

# Direction 1 (KonIQ-only Anti-Forgetting & Order-Invariance) Launcher
# Usage: bash scripts/run_d1_antiforget.sh [D1-W|D1-ANC-S1|D1-ANC-V2|D1-S1|D1-V1] [GPUS] [EPOCHS]
MODE="${1:?Specify MODE: D1-W|D1-ANC-S1|D1-ANC-V2|D1-S1|D1-V1}"
GPUS="${2:-${CUDA_VISIBLE_DEVICES:-2,5}}"
EPOCHS="${3:-3}"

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
if [ "$NPROC" -eq 2 ]; then GRAD_ACCUM=8
elif [ "$NPROC" -eq 4 ]; then GRAD_ACCUM=4
else GRAD_ACCUM=$(( (32 + 2 * NPROC - 1) / (2 * NPROC) )); fi

TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODELS="/data/langqingqian/scrst/data/models"

case "$MODE" in
  D1-W)
    echo "=== [D1-W] WiSE-FT Zero-Training Weight Interpolation Probes on GPUs=$GPUS ==="
    for ALPHA in 0.25 0.50 0.75; do
      TAG="${ALPHA/./p}"
      "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29701 \
        "$ROOT/src/eval_iqa.py" \
        --exp-name "D1_W_singvl_a${TAG}" \
        --model-path "$MODELS/SingVL_S1_4B" \
        --lora-adapter "$ROOT/outputs/D2_S1_singvl_best_e3/best_lora" \
        --merge-lora --weight-alpha "$ALPHA" --batch-size 1
    done
    # Also probe alpha=0.50 on Qwen3.5-4B (D2-V2)
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29702 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "D1_W_qwen35_a0p50" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --lora-adapter "$ROOT/outputs/D2_V2_qwen35_merger_vitlora_e3/best_lora" \
      --merge-lora --weight-alpha 0.50 --batch-size 1
    ;;

  D1-ANC-S1)
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29705 \
      "$ROOT/scripts/precompute_anchor_logits.py" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --out "$ROOT/outputs/anchor_logits/singvl_s1_4b_koniq7k.pt" \
      --batch-size 2
    ;;

  D1-ANC-V2)
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29706 \
      "$ROOT/scripts/precompute_anchor_logits.py" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --out "$ROOT/outputs/anchor_logits/qwen35_4b_koniq7k.pt" \
      --batch-size 2
    ;;

  D1-S1)
    EXP_NAME="D1_S1_singvl_orderaug_anc_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29711 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --epochs "$EPOCHS" --per-device-batch-size 2 --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --anchor-logits-path "$ROOT/outputs/anchor_logits/singvl_s1_4b_koniq7k.pt" \
      --lambda-anchor-kl 0.15 --lambda-l2sp 1e-4

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29721 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --batch-size 1

    # Also immediately evaluate WiSE-FT alpha=0.50 on D1-S1 (zero extra training!)
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29722 \
      "$ROOT/src/eval_iqa.py" \
      --exp-name "${EXP_NAME}_wise0p50" \
      --model-path "$MODELS/SingVL_S1_4B" \
      --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
      --merge-lora --weight-alpha 0.50 --batch-size 1
    ;;

  D1-V1)
    EXP_NAME="D1_V1_qwen35_orderaug_anc_e${EPOCHS}"
    mkdir -p "$ROOT/outputs/$EXP_NAME"
    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29712 \
      "$ROOT/src/train_lora.py" \
      --exp-name "$EXP_NAME" \
      --model-path "$MODELS/Qwen3.5-4B" \
      --epochs "$EPOCHS" --per-device-batch-size 2 --grad-accum-steps "$GRAD_ACCUM" \
      --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5 \
      --order-aug-prob 0.5 \
      --anchor-logits-path "$ROOT/outputs/anchor_logits/qwen35_4b_koniq7k.pt" \
      --lambda-anchor-kl 0.15 --lambda-l2sp 1e-4

    "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29723 \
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
