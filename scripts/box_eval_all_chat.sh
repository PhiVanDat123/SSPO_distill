#!/bin/bash
# Chat-template variant of box_eval_all.sh: same tasks/shots as Dat's protocol
# but with --apply_chat_template --fewshot_as_multiturn, so prompts go through
# the model's Qwen ChatML template. Results are NOT comparable to the paper
# table (leaderboard-v1 is no-template); kept in a separate output dir.
# Usage: bash scripts/box_eval_all_chat.sh <MODEL_PATH_OR_HF_ID>
set -uo pipefail
cd /workspace/SSPO_distill
source .venv-eval/bin/activate
export WANDB_MODE=offline
export HF_HOME=/workspace/.hf_home
export HF_HUB_ENABLE_HF_TRANSFER=0

MODEL_NAME="${1:?Usage: bash scripts/box_eval_all_chat.sh <MODEL_PATH_OR_HF_ID>}"
OUTROOT="eval_output_chat/$(basename "$MODEL_NAME")"
mkdir -p "$OUTROOT" logs

run_task () {  # gpu task fewshot
  local GPU="$1" TASKS="$2" FEWSHOT="$3"
  CUDA_VISIBLE_DEVICES="$GPU" lm_eval --model vllm \
    --model_args "pretrained=${MODEL_NAME},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
    --tasks "$TASKS" \
    --num_fewshot="$FEWSHOT" \
    --batch_size "auto:4" \
    --apply_chat_template \
    --fewshot_as_multiturn \
    --output_path "$OUTROOT/$TASKS" \
    --log_samples \
    > "logs/eval_chat_${TASKS}.log" 2>&1
  echo "$TASKS exit=$?"
}

# schedule: heavy tasks get their own GPU; light ones share sequentially
( run_task 0 mmlu 5 )                                  &
( run_task 1 hellaswag 10 )                            &
( run_task 2 arc_challenge 25; run_task 2 gsm8k 5 )    &
( run_task 3 winogrande 5; run_task 3 truthfulqa_mc2 0 ) &
wait

echo "=== RESULTS (chat template) ==="
python3 - "$OUTROOT" <<'EOF'
import json, glob, sys, os
metric_pref = {  # paper-table metric per task
    "arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none",
    "mmlu": "acc,none", "winogrande": "acc,none",
    "truthfulqa_mc2": "acc,none", "gsm8k": "exact_match,strict-match",
}
root = sys.argv[1]
for task in ["arc_challenge", "hellaswag", "mmlu", "truthfulqa_mc2", "winogrande", "gsm8k"]:
    files = sorted(glob.glob(f"{root}/{task}/**/results*.json", recursive=True), key=os.path.getmtime)
    if not files:
        print(f"{task:<18}MISSING")
        continue
    res = json.load(open(files[-1]))["results"][task]
    print(f"{task:<18}{res[metric_pref[task]]*100:.2f}")
EOF
echo "EVAL CHAT ALL DONE"
