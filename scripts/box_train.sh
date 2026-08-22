#!/bin/bash
# Full SSPO training run inside tmux (survives SSH drops). Attach: tmux attach -t sspo
set -euo pipefail
cd /workspace/SSPO_distill
mkdir -p logs

tmux new-session -d -s sspo "
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/sspo_qwen3_8b_to_1p7b.yaml \
  2>&1 | tee logs/train_\$(date +%Y%m%d_%H%M%S).log
"
echo "Training launched in tmux session 'sspo'"
