#!/bin/bash
# Waits for v3 training to finish, then runs the full leaderboard suite + wikitext +
# MMLU letter-bias stats on the v3 model.
set -uo pipefail
cd /workspace/SSPO_distill
V3DIR=saves_qwen3_pair/sspo_v3_qwen3-1.7b_lr5e-06_2ep_srkl0.3_nll0

echo '=== waiting for sspov3 training to start (preprocess + smoke must pass first) ==='
for i in $(seq 1 360); do
  tmux has-session -t =sspov3 2>/dev/null && break
  sleep 30
done
tmux has-session -t =sspov3 2>/dev/null || { echo 'sspov3 never appeared within 3h — preprocess or smoke failed?'; exit 1; }
echo '=== waiting for sspov3 training to end ==='
while tmux has-session -t =sspov3 2>/dev/null; do sleep 60; done
sleep 15
ls $V3DIR/model-*.safetensors >/dev/null 2>&1 || { echo 'V3 MODEL MISSING — aborting eval'; exit 1; }

echo '=== leaderboard suite on v3 ==='
bash scripts/box_eval_all.sh "$V3DIR"

echo '=== wikitext on v3 ==='
source .venv-eval/bin/activate
export HF_HOME=/workspace/.hf_home HF_HUB_ENABLE_HF_TRANSFER=0 WANDB_MODE=offline
CUDA_VISIBLE_DEVICES=0 lm_eval --model vllm \
  --model_args "pretrained=${V3DIR},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
  --tasks wikitext --batch_size auto:4 \
  --output_path eval_output_investigate/v3_wikitext > logs/inv_v3_wikitext.log 2>&1
echo "wikitext exit=$?"

echo '=== MMLU letter-bias stats on v3 ==='
D=$(dirname $(ls eval_output/$(basename $V3DIR)/mmlu/*/samples_mmlu_abstract_algebra_*.jsonl | head -1))
python3 scripts/mmlu_sample_stats.py "$D" | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k:v for k,v in d.items() if k!="per_subj"})'
echo 'V3 EVAL CHAIN DONE'
