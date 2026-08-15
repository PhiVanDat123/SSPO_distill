#!/bin/bash
# Run smoke A (gradient checkpointing ON) and B (OFF) back to back, with GPU memory sampling.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

pkill -f 'query-gpu=memory.used' 2>/dev/null || true
rm -f /workspace/gpumem.csv /workspace/gpumem_A.csv /workspace/gpumem_B.csv
( for i in $(seq 1 1200); do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd, >> /workspace/gpumem.csv; sleep 3; done ) &
SAMPLER_PID=$!

echo "=== SMOKE A: checkpointing ON ==="
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke.yaml > logs/smokeA.log 2>&1
echo "A_EXIT=$?"
mv /workspace/gpumem.csv /workspace/gpumem_A.csv 2>/dev/null || true

echo "=== SMOKE B: checkpointing OFF ==="
torchrun --nproc_per_node 4 --master_port 29502 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke_nockpt.yaml > logs/smokeB.log 2>&1
echo "B_EXIT=$?"
mv /workspace/gpumem.csv /workspace/gpumem_B.csv 2>/dev/null || true
kill $SAMPLER_PID 2>/dev/null || true

for v in A B; do
  echo "--- $v timing:"
  grep -E "train_runtime|train_samples_per_second|train_steps_per_second" "logs/smoke$v.log" | tail -3
  echo "--- $v tail:"
  tail -5 "logs/smoke$v.log"
done

python3 - <<'EOF'
import csv
for v in ['A', 'B']:
    try:
        rows = [list(map(int, r)) for r in csv.reader(open(f'/workspace/gpumem_{v}.csv')) if r]
        print(v, 'peak MiB per GPU:', [max(c) for c in zip(*rows)])
    except Exception as e:
        print(v, 'no mem data:', e)
EOF
echo ALL_DONE
