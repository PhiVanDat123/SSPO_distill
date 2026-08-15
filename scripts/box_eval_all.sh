#!/bin/bash
# Dat's benchmark protocol (Gen-DPO/eval_script), flags preserved verbatim,
# parallelized across the 4 H200s. Usage: bash scripts/box_eval_all.sh <MODEL_PATH_OR_HF_ID>
set -uo pipefail
cd /workspace/SSPO_distill
source .venv-eval/bin/activate
export WANDB_MODE=offline
export HF_HOME=/workspace/.hf_home
export HF_HUB_ENABLE_HF_TRANSFER=0

MODEL_NAME="${1:?Usage: bash scripts/box_eval_all.sh <MODEL_PATH_OR_HF_ID>}"
OUTROOT="eval_output/$(basename "$MODEL_NAME")"
mkdir -p "$OUTROOT" logs

run_task () {  # gpu task fewshot
  local GPU="$1" TASKS="$2" FEWSHOT="$3"
  CUDA_VISIBLE_DEVICES="$GPU" lm_eval --model vllm \
    --model_args "pretrained=${MODEL_NAME},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096" \
    --tasks "$TASKS" \
    --num_fewshot="$FEWSHOT" \
    --batch_size "auto:4" \
    --output_path "$OUTROOT/$TASKS" \
    --log_samples \
    > "logs/eval_${TASKS}.log" 2>&1
  echo "$TASKS exit=$?"
}

# schedule: heavy tasks get their own GPU; light ones share sequentially
( run_task 0 mmlu 5 )                                  &
( run_task 1 hellaswag 10 )                            &
( run_task 2 arc_challenge 25; run_task 2 gsm8k 5 )    &
( run_task 3 winogrande 5; run_task 3 truthfulqa_mc2 0 ) &
wait

echo "=== RESULTS ==="
python3 - "$OUTROOT" <<'EOF'
import json, glob, sys, os
metric_pref = {  # paper-table metric per task
    "arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none",
    "mmlu": "acc,none", "winogrande": "acc,none",
    "truthfulqa_mc2": "acc,none", "gsm8k": "exact_match,strict-match",
}
for task in ["arc_challenge", "hellaswag", "mmlu", "truthfulqa_mc2", "winogrande", "gsm8k"]:
    files = sorted(glob.glob(f"{sys.argv[1]}/{task}/**/results*.json", recursive=True), key=os.path.getmtime)
    if not files:
        print(f"{task:16s}  MISSING"); continue
    r = json.load(open(files[-1]))["results"]
    key = next(iter(r))  # task name (mmlu aggregates under 'mmlu')
    m = r.get(task, r[key])
    val = m.get(metric_pref[task]) or next((v for k, v in m.items() if k.startswith(("acc_norm", "acc", "exact_match")) and "stderr" not in k), None)
    print(f"{task:16s}  {100*val:.2f}")
EOF
echo "EVAL ALL DONE"
