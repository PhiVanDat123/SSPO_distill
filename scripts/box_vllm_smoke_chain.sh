#!/bin/bash
# Waits for the v3 train + eval sessions to release the GPUs, then smokes the
# colocated-vLLM generation path from .venv-vllm and prints an A/B timing summary
# against the HF-generate smoke (logs/smoke_v3.log).
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs

echo '=== waiting for v4 train + eval sessions to finish ==='
while tmux has-session -t =v4pipe 2>/dev/null || tmux has-session -t =sspov4 2>/dev/null || tmux has-session -t =evalv4 2>/dev/null || tmux has-session -t =sspov3 2>/dev/null || tmux has-session -t =evalv3 2>/dev/null; do
  sleep 120
done
sleep 15
ls .venv-vllm/bin/activate >/dev/null 2>&1 || { echo 'VLLM VENV MISSING — aborting'; exit 1; }
grep -q "VLLM VENV SETUP DONE" logs/vllm_venv_setup.log 2>/dev/null || { echo 'VLLM VENV SETUP INCOMPLETE — aborting'; exit 1; }

echo '=== SMOKE VLLM (colocated engine, 12 steps) ==='
source .venv-vllm/bin/activate
source scripts/common_env.sh
torchrun --nproc_per_node 4 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/qwen3_pair/smoke_vllm.yaml > logs/smoke_vllm.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_VLLM_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_vllm.log | tail -2
grep -oE "'sspo/gen_seconds': [0-9.]+|'sspo/unlabeled_path_seconds': [0-9.]+|'sspo/fixed_gen_logps': [-0-9.]+" logs/smoke_vllm.log | tail -6
if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE VLLM FAILED"
  grep -m3 -E '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback|ERROR' logs/smoke_vllm.log
  exit 1
fi
echo '=== A/B: HF smoke (smoke_v3) vs vLLM smoke ==='
echo "HF:   $(grep -oE 'train_runtime[^,}]*' logs/smoke_v3.log | tail -1)"
echo "vLLM: $(grep -oE 'train_runtime[^,}]*' logs/smoke_vllm.log | tail -1)"
echo 'VLLM SMOKE CHAIN DONE'
