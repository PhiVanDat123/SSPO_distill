#!/bin/bash
# SSPO-v2 pipeline: wait for the investigation evals to release the GPUs, run the
# 12-step smoke for the fixed code paths, and if it passes launch the full v2 run.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

echo "=== waiting for GPUs (mmluinv evals) ==="
while tmux has-session -t mmluinv 2>/dev/null; do sleep 30; done
sleep 10

echo "=== SMOKE V2 (padding fix + teacher-scored u-loss + NLL anchor) ==="
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke_v2.yaml > logs/smoke_v2.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_v2.log | tail -2
# surface the new diagnostics from the last logged step
grep -oE "'sspo/fixed_gen_logps': [-0-9.]+|'sspo/nll_anchor': [-0-9.]+|'sspo/gamma': [0-9.]+" logs/smoke_v2.log | tail -6

if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE V2 FAILED — not launching full run"
  grep -m2 -E '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' logs/smoke_v2.log
  exit 1
fi

echo "=== SMOKE V2 PASSED — launching full v2 run in tmux session 'sspov2' ==="
tmux kill-session -t sspov2 2>/dev/null || true
tmux new-session -d -s sspov2 "
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/sspo_v2_qwen3_8b_to_1p7b.yaml \
  2>&1 | tee logs/train_v2.log
echo TRAINING_V2_ENDED
"
echo "V2 LAUNCHED"
