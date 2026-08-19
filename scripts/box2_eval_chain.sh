#!/bin/bash
# Waits for pair-2 training, then runs the leaderboard suite + wikitext on the result.
set -uo pipefail
cd /workspace/SSPO_distill
P2DIR=saves_qwen3_pair2/sspo_qwen3-0.6b_from-1.7b_lr1e-06_1ep_srkl0.3_nll0

echo '=== waiting for sspop2 to start (smoke must pass first) ==='
for i in $(seq 1 360); do
  tmux has-session -t =sspop2 2>/dev/null && break
  sleep 30
done
tmux has-session -t =sspop2 2>/dev/null || { echo 'sspop2 never appeared within 3h'; exit 1; }
echo '=== waiting for sspop2 to end ==='
while tmux has-session -t =sspop2 2>/dev/null; do sleep 60; done
sleep 15
ls $P2DIR/model-*.safetensors >/dev/null 2>&1 || { echo 'P2 MODEL MISSING — aborting eval'; exit 1; }

echo '=== leaderboard suite on pair-2 model ==='
bash scripts/box2_eval_all.sh "$P2DIR"

echo '=== wikitext ==='
source .venv-eval/bin/activate
export HF_HOME=/workspace/.hf_home HF_HUB_ENABLE_HF_TRANSFER=0 WANDB_MODE=offline
CUDA_VISIBLE_DEVICES=0 lm_eval --model vllm \
  --model_args "pretrained=${P2DIR},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
  --tasks wikitext --batch_size auto:4 \
  --output_path eval_output_investigate/p2_wikitext > logs/p2_wikitext.log 2>&1
echo "wikitext exit=$?"
echo 'P2 EVAL CHAIN DONE'
