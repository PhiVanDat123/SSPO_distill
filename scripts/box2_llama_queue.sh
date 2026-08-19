#!/bin/bash
# Queued llama pair (8b teacher -> 1b student): waits for the qwen pair-2 run + eval to
# release the GPUs, then smoke -> full train -> leaderboard eval -> wikitext, all in the
# foreground of one session (no nested tmux).
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs
L1DIR=saves_llama_pair/sspo_llama-1b_from-8b_lr1e-06_1ep_srkl0.3_nll0

echo '=== waiting for qwen pair-2 (sspop2 + evalp2) to finish ==='
sleep 120   # let the qwen chain create its sessions first
while tmux has-session -t =p2pipe 2>/dev/null || tmux has-session -t =sspop2 2>/dev/null || tmux has-session -t =evalp2 2>/dev/null; do
  sleep 120
done
sleep 15

source .venv-vllm/bin/activate
source scripts/common_env.sh

echo '=== SMOKE LLAMA (12 steps) ==='
torchrun --nproc_per_node 2 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/llama_pair/smoke_l1.yaml > logs/smoke_l1.log 2>&1
SMOKE_EXIT=$?
echo "SMOKE_L1_EXIT=$SMOKE_EXIT"
grep -E "train_runtime|train_loss" logs/smoke_l1.log | tail -2
grep -oE "'sspo/fixed_gen_logps': [-0-9.]+|'sspo/gen_seconds': [0-9.]+" logs/smoke_l1.log | tail -4
if [ "$SMOKE_EXIT" -ne 0 ]; then
  echo "SMOKE LLAMA FAILED — stopping queue"
  grep -m3 -aE '\[rank[0-9]\]: [A-Za-z.]*Error|Traceback' logs/smoke_l1.log
  exit 1
fi

echo '=== TRAIN LLAMA PAIR (full) ==='
torchrun --nproc_per_node 2 --master_port 29501 src_sspo/llamafactory/launcher.py examples/train/llama_pair/sspo_8b_to_1b.yaml 2>&1 | tee logs/train_l1.log
ls $L1DIR/model-*.safetensors >/dev/null 2>&1 || { echo 'LLAMA MODEL MISSING — stopping queue'; exit 1; }

echo '=== EVAL LLAMA PAIR ==='
bash scripts/box2_eval_all.sh "$L1DIR"

echo '=== wikitext ==='
source .venv-eval/bin/activate
export HF_HOME=/workspace/.hf_home HF_HUB_ENABLE_HF_TRANSFER=0 WANDB_MODE=offline
CUDA_VISIBLE_DEVICES=0 lm_eval --model vllm \
  --model_args "pretrained=${L1DIR},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
  --tasks wikitext --batch_size auto:4 \
  --output_path eval_output_investigate/l1_wikitext > logs/l1_wikitext.log 2>&1
echo "wikitext exit=$?"
echo 'LLAMA PAIR DONE'
