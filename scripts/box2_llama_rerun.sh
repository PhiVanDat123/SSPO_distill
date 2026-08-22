#!/bin/bash
# Llama pair RERUN with the NLL anchor: waits for the baseline evals to finish, then
# full train -> leaderboard eval -> wikitext (smoke skipped: same code paths as pair-1).
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs
L1DIR=saves_llama_pair/sspo_llama-1b_from-8b_lr1e-06_1ep_srkl0.3_nll0.5

echo '=== waiting for the baseline evals to finish ==='
while tmux has-session -t =baselines 2>/dev/null; do
  sleep 120
done
sleep 15

source .venv-vllm/bin/activate
source scripts/common_env.sh

echo '=== TRAIN LLAMA PAIR (full) ==='
torchrun --nproc_per_node 2 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/llama_pair/sspo_8b_to_1b_nll.yaml 2>&1 | tee logs/train_l1_nll.log
ls $L1DIR/model*.safetensors >/dev/null 2>&1 || { echo 'LLAMA MODEL MISSING — stopping queue'; exit 1; }

echo '=== EVAL LLAMA PAIR ==='
bash scripts/box2_eval_all.sh "$L1DIR"

echo '=== wikitext ==='
source .venv-eval/bin/activate
export HF_HOME=/workspace/.hf_home HF_HUB_ENABLE_HF_TRANSFER=0 WANDB_MODE=offline
CUDA_VISIBLE_DEVICES=0 lm_eval --model vllm \
  --model_args "pretrained=${L1DIR},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
  --tasks wikitext --batch_size auto:4 \
  --output_path eval_output_investigate/l1_nll_wikitext > logs/l1_nll_wikitext.log 2>&1
echo "wikitext exit=$?"
echo 'LLAMA NLL RERUN DONE'
