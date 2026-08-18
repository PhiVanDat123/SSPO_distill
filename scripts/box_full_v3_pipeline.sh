#!/bin/bash
# SSPO-v3 full-data pipeline: build fb1.0/ch1.0 data, smoke the nll=0 code path
# (on the small fb0.1 set — fast), then launch the full v3 run via box_smoke_then_v3.sh.
set -uo pipefail
cd /workspace/SSPO_distill
mkdir -p logs

echo "=== PREPROCESS fb1.0/ch1.0 ==="
bash scripts/box_preprocess_full.sh > logs/preprocess_full.log 2>&1
PREP_EXIT=$?
tail -3 logs/preprocess_full.log
if [ "$PREP_EXIT" -ne 0 ] || ! grep -q "PREPROCESS FULL DONE" logs/preprocess_full.log; then
  echo "PREPROCESS FAILED — aborting"
  exit 1
fi

bash scripts/box_smoke_then_v3.sh
