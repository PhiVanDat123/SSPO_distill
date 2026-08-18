#!/bin/bash
# SSPO-v3 pipeline (v2 recipe, NLL anchor removed): run the 12-step smoke for the
# nll_coef=0 path, and if it passes launch the full v3 run in tmux 'sspov3'.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
mkdir -p logs

echo "=== SMOKE V3 (v2 fixes, sspo_nll_coef=0) ==="
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke_v3.yaml > logs/smoke_v3.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_v3.log | tail -2
# surface diagnostics from the last logged steps; nll_anchor must NOT appear with coef 0
grep -oE "'sspo/fixed_gen_logps': [-0-9.]+|'sspo/gamma': [0-9.]+" logs/smoke_v3.log | tail -4
if grep -q "sspo/nll_anchor" logs/smoke_v3.log; then
  echo "UNEXPECTED: nll_anchor metric logged despite sspo_nll_coef=0"
fi

if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE V3 FAILED — not launching full run"
  grep -m2 -E '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' logs/smoke_v3.log
  exit 1
fi

echo "=== SMOKE V3 PASSED — launching full v3 run in tmux session 'sspov3' ==="
tmux kill-session -t =sspov3 2>/dev/null || true  # "=" forces exact match: plain -t prefix-matches other session names
tmux new-session -d -s sspov3 "
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 \
  src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/sspo_v3_qwen3_8b_to_1p7b.yaml \
  2>&1 | tee logs/train_v3.log
"
echo "V3 LAUNCHED"
