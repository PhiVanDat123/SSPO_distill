#!/bin/bash
# One-shot setup for the 2xH200 box (pair 2: qwen3-1.7b teacher -> qwen3-0.6b student):
# training venv (vllm colocate stack), eval venv (pinned benchmark stack), data preprocess.
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs

echo "=== 1/3 training venv (.venv-vllm) ==="
bash scripts/box_vllm_venv_setup.sh > logs/setup_venv_vllm.log 2>&1
grep -q "VLLM VENV SETUP DONE" logs/setup_venv_vllm.log || { echo "TRAIN VENV FAILED"; tail -5 logs/setup_venv_vllm.log; exit 1; }
echo "train venv OK"

echo "=== 2/3 eval venv (.venv-eval, pinned to the established protocol) ==="
export UV_HTTP_TIMEOUT=1800
uv venv .venv-eval --python 3.12 --seed --clear > logs/setup_venv_eval.log 2>&1
source .venv-eval/bin/activate
# no [vllm] extra: its pin conflicts with the protocol vllm; lm_eval only needs vllm importable
uv pip install "lm_eval==0.4.12" "vllm==0.11.0" "transformers==4.56.2" >> logs/setup_venv_eval.log 2>&1
python -c "import lm_eval, vllm, torch; print('lm_eval', lm_eval.__version__, '| vllm', vllm.__version__, '| torch', torch.__version__)" || { echo "EVAL VENV FAILED"; exit 1; }
deactivate

echo "=== 3/3 preprocess fb0.1/ch0.1 (public datasets) ==="
source .venv-vllm/bin/activate
source scripts/common_env.sh
python preprocessing_data/preprocessing_ultrachat.py \
  --feedback_dataset pvdhihihi/ultra-feedback \
  --feedback_train_split train \
  --feedback_eval_split test \
  --fb 0.1 \
  --ch 0.1 > logs/setup_preprocess.log 2>&1 || { echo "PREPROCESS FAILED"; tail -5 logs/setup_preprocess.log; exit 1; }
python - <<'EOF'
import json
d = json.load(open('./data/ultra_combined_fb0.1_ch0.1.json'))
lab = sum(1 for x in d if x['chosen'])
unl = sum(1 for x in d if x['unlabeled'])
print(f"total={len(d)} labeled={lab} unlabeled={unl} gamma_min={lab/(lab+unl):.4f}")
EOF
echo "BOX2 SETUP DONE"
