#!/bin/bash
# Upload the final trained model to HF (private repo under vukien2301).
# Usage: bash scripts/box_upload.sh [output_dir] [repo_id]
set -euo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh

OUTPUT_DIR="${1:-./saves_qwen3_pair/sspo_full_qwen3-1.7b_from-8b-dpo_fb0.1_ch0.1_lr1e-05_beta10.0_gamma2.0_tb8x4ga2}"
REPO_ID="${2:-vukien2301/qwen3-1.7b-sspo-ultrafeedback}"

python - "$OUTPUT_DIR" "$REPO_ID" <<'EOF'
import sys, os
from huggingface_hub import HfApi

output_dir, repo_id = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

# final model lives at output_dir root; best_model/ = best-eval checkpoint (step 600).
# Retry on transient LFS errors — already-uploaded blobs are skipped on retry.
import time
for attempt in range(1, 6):
    try:
        api.upload_folder(
            folder_path=output_dir,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["checkpoint-*", "*.pth", "optimizer*", "scheduler*", "rng_state*", "global_step*"],
            commit_message="SSPO full run: student vukien2301/qwen3-1.7b-deita-sft-student, "
                           "teacher vukien2301/qwen3-8b-ultrafeedback-dpo-teacher, "
                           "fb0.1/ch0.1 ultra-feedback+ultrachat, simpo-base, srkl 0.1",
        )
        break
    except Exception as e:
        print(f"attempt {attempt} failed: {e}")
        if attempt == 5:
            raise
        time.sleep(30)
print(f"UPLOADED to https://huggingface.co/{repo_id}")
EOF

# include the exact training config and log for reproducibility
python - "$REPO_ID" <<'EOF'
import sys
from huggingface_hub import HfApi
api = HfApi()
repo_id = sys.argv[1]
for f, dest in [
    ("examples/train/qwen3_pair/sspo_qwen3_8b_to_1p7b.yaml", "training_config.yaml"),
    ("logs/train_full.log", "train_full.log"),
]:
    try:
        api.upload_file(path_or_fileobj=f, path_in_repo=dest, repo_id=repo_id, repo_type="model")
        print("uploaded", dest)
    except Exception as e:
        print("skip", f, e)
EOF
echo "UPLOAD DONE"
