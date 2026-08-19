#!/bin/bash
# Pair-2 pipeline: 12-step smoke, then launch the full run in tmux 'sspop2'.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv-vllm/bin/activate
source scripts/common_env.sh
mkdir -p logs

echo "=== SMOKE P2 (0.6b student, 1.7b teacher, vLLM colocate, 2 GPUs) ==="
torchrun --nproc_per_node 2 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair2/smoke_p2.yaml > logs/smoke_p2.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_p2.log | tail -2
grep -oE "'sspo/fixed_gen_logps': [-0-9.]+|'sspo/gen_seconds': [0-9.]+|'sspo/gamma': [0-9.]+" logs/smoke_p2.log | tail -6

if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE P2 FAILED — not launching full run"
  grep -m3 -aE '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' logs/smoke_p2.log
  exit 1
fi

echo "=== SMOKE P2 PASSED — launching full run in tmux session 'sspop2' ==="
tmux kill-session -t =sspop2 2>/dev/null || true
tmux new-session -d -s sspop2 "
cd /workspace/SSPO_distill
source .venv-vllm/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 2 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair2/sspo_1p7b_to_0p6b.yaml \
  2>&1 | tee logs/train_p2.log
"
echo "P2 LAUNCHED"
