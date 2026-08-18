#!/bin/bash
# Build ultra_combined_fb1.0_ch1.0 from pvdhihihi/ultra-feedback + UltraChat (full data).
# NOTE: this HF dataset uses splits `train`/`test`, not the README's `train_prefs`/`test_prefs`.
set -euo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh

python preprocessing_data/preprocessing_ultrachat.py \
  --feedback_dataset pvdhihihi/ultra-feedback \
  --feedback_train_split train \
  --feedback_eval_split test \
  --fb 1.0 \
  --ch 1.0

python - <<'EOF'
import json
d = json.load(open('./data/ultra_combined_fb1.0_ch1.0.json'))
lab = sum(1 for x in d if x['chosen'])
unl = sum(1 for x in d if x['unlabeled'])
print(f"total={len(d)} labeled={lab} unlabeled={unl} gamma_min={lab/(lab+unl):.4f}")
EOF
echo "PREPROCESS FULL DONE"
