#!/bin/bash
# Build ultra_combined_fb0.1_ch0.1 from pvdhihihi/ultra-feedback + UltraChat.
# NOTE: this HF dataset uses splits `train`/`test`, not the README's `train_prefs`/`test_prefs`.
set -euo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh

python preprocessing_data/preprocessing_ultrachat.py \
  --feedback_dataset pvdhihihi/ultra-feedback \
  --feedback_train_split train \
  --feedback_eval_split test \
  --fb 0.1 \
  --ch 0.1

python - <<'EOF'
import json
d = json.load(open('./data/ultra_combined_fb0.1_ch0.1.json'))
lab = sum(1 for x in d if x['chosen'])
unl = sum(1 for x in d if x['unlabeled'])
print(f"total={len(d)} labeled={lab} unlabeled={unl} gamma_min={lab/(lab+unl):.4f}")
EOF
echo "PREPROCESS DONE"
