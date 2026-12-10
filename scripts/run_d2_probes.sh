#!/usr/bin/env bash
set -euo pipefail

# Stage 0 Zero-Training Probes for Direction 2
# Usage: bash scripts/run_d2_probes.sh [CUDA_VISIBLE_DEVICES]
GPUS="${1:-${CUDA_VISIBLE_DEVICES:-0,1}}"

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
TORCHRUN="/data/langqingqian/scrst/envs/jev-iqa/bin/torchrun"
ROOT="/data/langqingqian/scrst/jeviqa"
MODELS="/data/langqingqian/scrst/data/models"

echo "=== Stage 0 Probes on GPUs=$GPUS (nproc=$NPROC) ==="

# D2-0a: Native Zero-Interpolation Resolution [65536, 1048576] on KONIQ & KADID10K
# (Verified 100% of AGIQA3K and 99.91% of LIVE-WILD have identical dimensions to baseline)
echo "--- [D2-0a-1] B0 (Qwen3.5-4B ZS) @ native_res (KONIQ, KADID10K) ---"
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29601 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name D2_0a_B0_native_res \
  --model-path "$MODELS/Qwen3.5-4B" \
  --min-pixels 65536 --max-pixels 1048576 \
  --datasets KONIQ KADID10K \
  --skip-order-bias --batch-size 1

echo "--- [D2-0a-2] B1 (SingVL_S1_4B ZS) @ native_res (KONIQ, KADID10K) ---"
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29602 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name D2_0a_B1_native_res \
  --model-path "$MODELS/SingVL_S1_4B" \
  --min-pixels 65536 --max-pixels 1048576 \
  --datasets KONIQ KADID10K \
  --skip-order-bias --batch-size 1

echo "--- [D2-0a-3] B2 (Qwen3.5-4B + LoRA) @ native_res (KONIQ, KADID10K) ---"
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29603 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name D2_0a_B2_native_res \
  --model-path "$MODELS/Qwen3.5-4B" \
  --lora-adapter "$ROOT/outputs/B2_qwen35_4b_lora_koniq/best_lora" \
  --merge-lora \
  --min-pixels 65536 --max-pixels 1048576 \
  --datasets KONIQ KADID10K \
  --skip-order-bias --batch-size 1

echo "--- [D2-0a-4] B3 (SingVL_S1_4B + LoRA) @ native_res (KONIQ, KADID10K) ---"
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29604 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name D2_0a_B3_native_res \
  --model-path "$MODELS/SingVL_S1_4B" \
  --lora-adapter "$ROOT/outputs/B3_singvl_s1_4b_lora_koniq/best_lora" \
  --merge-lora \
  --min-pixels 65536 --max-pixels 1048576 \
  --datasets KONIQ KADID10K \
  --skip-order-bias --batch-size 1

# D2-0b: Zero-shot Qwen3.5-4B with forced prefix_bidir across all 4 datasets + LIVE-WILD order bias
echo "--- [D2-0b] B0 (Qwen3.5-4B ZS) + force_prefix_bidir (full 4 datasets + order bias) ---"
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29605 \
  "$ROOT/src/eval_iqa.py" \
  --exp-name D2_0b_B0_prefix_bidir_zs \
  --model-path "$MODELS/Qwen3.5-4B" \
  --force-prefix-bidir \
  --batch-size 1

echo "=== Stage 0 Probes Completed ==="
