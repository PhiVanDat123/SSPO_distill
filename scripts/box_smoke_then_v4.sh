#!/bin/bash
# SSPO-v4 pipeline (forward-KL distillation): run the 12-step smoke for the
# sspo_kl_direction=forward path, and if it passes launch the full v3 run in tmux 'sspov4'.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

echo "=== SMOKE V4 (sspo_kl_direction=forward) ==="
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke_v4.yaml > logs/smoke_v4.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_v4.log | tail -2
# surface diagnostics from the last logged steps
grep -oE "'sspo/fixed_gen_logps': [-0-9.]+|'sspo/gamma': [0-9.]+" logs/smoke_v4.log | tail -4

if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE V4 FAILED — not launching full run"
  grep -m2 -E '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' logs/smoke_v4.log
  exit 1
fi

echo "=== SMOKE V4 PASSED — launching full v3 run in tmux session 'sspov4' ==="
tmux kill-session -t =sspov4 2>/dev/null || true  # "=" forces exact match: plain -t prefix-matches other session names
tmux new-session -d -s sspov4 "
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/sspo_v4_qwen3_8b_to_1p7b.yaml \
  2>&1 | tee logs/train_v4.log
"
echo "V4 LAUNCHED"
