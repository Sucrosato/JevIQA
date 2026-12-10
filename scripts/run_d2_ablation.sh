#!/usr/bin/env bash
set -euo pipefail

# Direction 2 Ablation Launcher (Train + Full 4-Dataset & Order-Bias Eval)
# Usage: bash scripts/run_d2_ablation.sh [D2-A1|D2-A2|D2-A3|D2-V1|D2-V2|D2-S1] [GPUS] [EPOCHS]
EXP="${1:?Specify EXP: D2-A1|D2-A2|D2-A3|D2-V1|D2-V2|D2-S1}"
GPUS="${2:-${CUDA_VISIBLE_DEVICES:-0,1}}"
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
# Keep global effective batch_size = 32 across 2 or 4 GPUs (per_device_bs=2)
if [ "$NPROC" -ge 6 ]; then
  GRAD_ACCUM=3
elif [ "$NPROC" -eq 4 ]; then
  GRAD_ACCUM=4
elif [ "$NPROC" -eq 2 ]; then
  GRAD_ACCUM=8
else
  GRAD_ACCUM=$(( (32 + 2 * NPROC - 1) / (2 * NPROC) ))
fi

TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODELS="/data/langqingqian/scrst/data/models"

TRAIN_EXTRA=()
EVAL_EXTRA=()

case "$EXP" in
  D2-A1)
    EXP_NAME="D2_A1_qwen35_prefix_bidir_e${EPOCHS}"
    MODEL_PATH="$MODELS/Qwen3.5-4B"
    PORT=29611
    TRAIN_EXTRA+=(--force-prefix-bidir)
    EVAL_EXTRA+=(--force-prefix-bidir)
    ;;
  D2-A2)
    EXP_NAME="D2_A2_qwen35_native_res_e${EPOCHS}"
    MODEL_PATH="$MODELS/Qwen3.5-4B"
    PORT=29612
    TRAIN_EXTRA+=(--min-pixels 65536 --max-pixels 1048576)
    EVAL_EXTRA+=(--min-pixels 65536 --max-pixels 1048576)
    ;;
  D2-A3)
    EXP_NAME="D2_A3_qwen35_bidir_singvl_prompt_e${EPOCHS}"
    MODEL_PATH="$MODELS/Qwen3.5-4B"
    PORT=29613
    TRAIN_EXTRA+=(--force-prefix-bidir --prompt-style singvl_s1)
    EVAL_EXTRA+=(--force-prefix-bidir --prompt-style singvl_s1)
    ;;
  D2-V1)
    EXP_NAME="D2_V1_qwen35_merger_e${EPOCHS}"
    MODEL_PATH="$MODELS/Qwen3.5-4B"
    PORT=29621
    TRAIN_EXTRA+=(--min-pixels 65536 --max-pixels 1048576 --unfreeze-projector --vision-lr 2e-5)
    EVAL_EXTRA+=(--min-pixels 65536 --max-pixels 1048576)
    ;;
  D2-V2)
    EXP_NAME="D2_V2_qwen35_merger_vitlora_e${EPOCHS}"
    MODEL_PATH="$MODELS/Qwen3.5-4B"
    PORT=29622
    TRAIN_EXTRA+=(--min-pixels 65536 --max-pixels 1048576 --unfreeze-projector --vision-lora-r 8 --vision-lr 2e-5)
    EVAL_EXTRA+=(--min-pixels 65536 --max-pixels 1048576)
    ;;
  D2-S1)
    EXP_NAME="D2_S1_singvl_best_e${EPOCHS}"
    MODEL_PATH="$MODELS/SingVL_S1_4B"
    PORT=29631
    TRAIN_EXTRA+=(--min-pixels 65536 --max-pixels 1048576 --unfreeze-projector --vision-lr 2e-5)
    EVAL_EXTRA+=(--min-pixels 65536 --max-pixels 1048576)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 1
    ;;
esac

mkdir -p "$ROOT/outputs/$EXP_NAME"

echo "=== Training $EXP_NAME on GPUs=$GPUS (nproc=$NPROC, grad_accum=$GRAD_ACCUM, epochs=$EPOCHS) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$PORT" \
  "$ROOT/src/train_lora.py" \
  --exp-name "$EXP_NAME" \
  --model-path "$MODEL_PATH" \
  --epochs "$EPOCHS" \
  --per-device-batch-size 2 \
  --grad-accum-steps "$GRAD_ACCUM" \
  "${TRAIN_EXTRA[@]}"

echo "=== Full Multi-Dataset Evaluation for $EXP_NAME (best_lora) ==="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$((PORT + 100))" \
  "$ROOT/src/eval_iqa.py" \
  --exp-name "$EXP_NAME" \
  --model-path "$MODEL_PATH" \
  --lora-adapter "$ROOT/outputs/$EXP_NAME/best_lora" \
  --merge-lora \
  --batch-size 1 \
  "${EVAL_EXTRA[@]}"
