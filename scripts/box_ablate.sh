#!/bin/bash
# 1-epoch loss-component ablation study on the v2 recipe (vLLM generation, all arms):
#   full (baseline) / no_nll / no_srkl / no_uloss
# Trains each arm, then runs the leaderboard suite on its final model. Sequential.
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs

ARMS="full no_nll no_srkl no_uloss"
for ARM in $ARMS; do
  echo "=== ARM $ARM: TRAIN ==="
  source .venv-vllm/bin/activate
  source scripts/common_env.sh
  torchrun --nproc_per_node 4 --master_port 29501 \
    src_sspo/llamafactory/launcher.py "examples/train/qwen3_pair/ablate/${ARM}.yaml" \
    > "logs/ablate_${ARM}_train.log" 2>&1
  EXIT=$?
  echo "ARM ${ARM} TRAIN_EXIT=${EXIT}"
  grep -E "train_runtime|train_loss" "logs/ablate_${ARM}_train.log" | tail -2
  if [ "$EXIT" -ne 0 ] || ! ls "saves_qwen3_pair/ablate_${ARM}"/model-*.safetensors >/dev/null 2>&1; then
    echo "ARM ${ARM} FAILED"
    grep -m3 -aE '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' "logs/ablate_${ARM}_train.log"
    continue
  fi
  echo "=== ARM $ARM: EVAL ==="
  bash scripts/box_eval_all.sh "saves_qwen3_pair/ablate_${ARM}" > "logs/ablate_${ARM}_eval.log" 2>&1
  grep -A8 "=== RESULTS ===" "logs/ablate_${ARM}_eval.log" | tail -8
  echo "ARM ${ARM} EVALED"
done

echo "=== ABLATION SUMMARY ==="
for ARM in $ARMS; do
  echo "--- $ARM"
  grep -A8 "=== RESULTS ===" "logs/ablate_${ARM}_eval.log" 2>/dev/null | tail -7
done
echo "ABLATION STUDY DONE"
