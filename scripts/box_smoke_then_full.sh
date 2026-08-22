#!/bin/bash
# Rerun smoke A (checkpointing ON, non-reentrant) and, if it passes, launch the full run in tmux.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

pkill -f 'query-gpu=memory.used' 2>/dev/null || true
rm -f /workspace/gpumem.csv
( for i in $(seq 1 400); do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd, >> /workspace/gpumem.csv; sleep 3; done ) &
SAMPLER_PID=$!

echo "=== SMOKE A (non-reentrant ckpt) ==="
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke.yaml > logs/smokeA.log 2>&1
A_EXIT=$?
kill $SAMPLER_PID 2>/dev/null || true
echo "A_EXIT=$A_EXIT"
grep -E "train_runtime|train_samples_per_second|train_steps_per_second|train_loss" logs/smokeA.log | tail -4
python3 -c "
import csv
rows=[list(map(int,r)) for r in csv.reader(open('/workspace/gpumem.csv')) if r]
print('peak MiB per GPU:', [max(c) for c in zip(*rows)] if rows else 'none')"

if [ "$A_EXIT" -ne 0 ]; then
  echo "SMOKE FAILED — not launching full run"
  grep -m1 -E '\[rank[0-9]\]: [A-Za-z.]*Error' logs/smokeA.log
  exit 1
fi

echo "=== SMOKE PASSED — launching full run in tmux session 'sspo' ==="
tmux kill-session -t sspo 2>/dev/null || true
tmux new-session -d -s sspo "
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/sspo_qwen3_8b_to_1p7b.yaml \
  2>&1 | tee logs/train_full.log
"
sleep 5
tmux has-session -t sspo && echo "FULL RUN LAUNCHED"
