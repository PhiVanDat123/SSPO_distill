#!/bin/bash
# 12-step smoke test on all 4 GPUs: validates Qwen3 loading, SSPO loss path, DDP, memory.
set -euo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke.yaml \
  2>&1 | tee logs/smoke.log
echo "SMOKE DONE"
