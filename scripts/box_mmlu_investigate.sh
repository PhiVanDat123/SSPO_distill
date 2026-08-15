#!/bin/bash
# MMLU-regression investigation evals:
#   Phase 1: full leaderboard-v1 suite on the SFT student (the pre-SSPO baseline)
#   Phase 2: MMLU on checkpoint-600 + the 8B teacher; wikitext ppl on student/ckpt600/final
set -uo pipefail
cd /workspace/SSPO_distill
source .venv-eval/bin/activate
export WANDB_MODE=offline
export HF_HOME=/workspace/.hf_home
export HF_HUB_ENABLE_HF_TRANSFER=0

STUDENT=vukien2301/qwen3-1.7b-deita-sft-student
TEACHER=vukien2301/qwen3-8b-ultrafeedback-dpo-teacher
FINAL=saves_qwen3_pair/sspo_full_qwen3-1.7b_from-8b-dpo_fb0.1_ch0.1_lr1e-05_beta10.0_gamma2.0_tb8x4ga2
CKPT600="$FINAL/checkpoint-600"

echo "=== PHASE 1: baseline suite on SFT student ==="
bash scripts/box_eval_all.sh "$STUDENT"

echo "=== PHASE 2: trajectory + teacher + wikitext ==="
run2 () {  # gpu model tasks fewshot outname extra_model_args
  local GPU="$1" MODEL="$2" TASKS="$3" FEWSHOT="$4" OUTNAME="$5" EXTRA="${6:-}"
  CUDA_VISIBLE_DEVICES="$GPU" lm_eval --model vllm \
    --model_args "pretrained=${MODEL},tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.75,max_model_len=4096${EXTRA}" \
    --tasks "$TASKS" \
    --num_fewshot="$FEWSHOT" \
    --batch_size "auto:4" \
    --output_path "eval_output_investigate/$OUTNAME" \
    > "logs/inv_${OUTNAME}.log" 2>&1
  echo "$OUTNAME exit=$?"
}

( run2 0 "$CKPT600" mmlu 5 ckpt600_mmlu ",tokenizer=$FINAL" ) &
( run2 1 "$TEACHER" mmlu 5 teacher_mmlu ) &
( run2 2 "$STUDENT" wikitext 0 student_wikitext; \
  run2 2 "$FINAL" wikitext 0 final_wikitext ) &
( run2 3 "$CKPT600" wikitext 0 ckpt600_wikitext ",tokenizer=$FINAL" ) &
wait

echo "INVESTIGATE EVALS DONE"
