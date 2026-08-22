#!/bin/bash
# Push v2 (model + trajectory checkpoints + eval outputs) and the four ablation arms
# (models + benchmark results + per-sample inference outputs) to private HF repos.
set -uo pipefail
cd /workspace/SSPO_distill
source .venv/bin/activate
source scripts/common_env.sh

echo '=== waiting for the ablation study to finish ==='
while tmux has-session -t =ablate 2>/dev/null; do sleep 60; done

python - <<'EOF'
import time
from huggingface_hub import HfApi

api = HfApi()
print("whoami:", api.whoami()["name"])

def up(folder, repo, path_in_repo=None, ignore=None, msg=""):
    for attempt in range(1, 6):
        try:
            api.upload_folder(folder_path=folder, repo_id=repo, repo_type="model",
                              path_in_repo=path_in_repo or ".",
                              ignore_patterns=ignore or [], commit_message=msg or f"upload {folder}")
            print("UP OK", folder, "->", repo, path_in_repo or "/")
            return
        except Exception as e:
            print(f"attempt {attempt} failed for {folder}: {e}")
            if attempt == 5: raise
            time.sleep(30)

# ---- repo 1: v2 (paper-relevant model) ----
V2 = "saves_qwen3_pair/sspo_v2_qwen3-1.7b_lr1e-06_1ep_srkl0.3_nll0.5"
R1 = "vukien2301/qwen3-1.7b-sspo-v2-ultrafeedback"
api.create_repo(R1, repo_type="model", private=True, exist_ok=True)
up(V2, R1, ignore=["checkpoint-*"],
   msg="SSPO v2 final + best_model: lr 1e-6, 1 ep, reverse KL 0.3, NLL 0.5, fb0.1/ch0.1; avg 61.03")
for ck in ["checkpoint-100", "checkpoint-200", "checkpoint-300", "checkpoint-373"]:
    up(f"{V2}/{ck}", R1, path_in_repo=ck, msg=f"v2 trajectory {ck} (weights only)")
up("eval_output/sspo_v2_qwen3-1.7b_lr1e-06_1ep_srkl0.3_nll0.5", R1, path_in_repo="eval_output",
   msg="leaderboard-v1 results + per-sample outputs")
for f, dest in [("examples/train/qwen3_pair/sspo_v2_qwen3_8b_to_1p7b.yaml", "training_config.yaml"),
                ("logs/train_v2.log", "train_v2.log")]:
    try:
        api.upload_file(path_or_fileobj=f, path_in_repo=dest, repo_id=R1, repo_type="model")
        print("file OK", dest)
    except Exception as e:
        print("file skip", f, e)

# ---- repo 2: ablation study ----
R2 = "vukien2301/qwen3-1.7b-sspo-ablations"
api.create_repo(R2, repo_type="model", private=True, exist_ok=True)
for arm in ["full", "no_nll", "no_srkl", "no_uloss"]:
    up(f"saves_qwen3_pair/ablate_{arm}", R2, path_in_repo=arm,
       msg=f"ablation arm {arm}: v2 recipe minus one loss component, 1 ep, vLLM generation")
    up(f"eval_output/ablate_{arm}", R2, path_in_repo=f"{arm}/eval_output",
       msg=f"{arm}: leaderboard-v1 results + per-sample outputs")
    for f, dest in [(f"examples/train/qwen3_pair/ablate/{arm}.yaml", f"{arm}/training_config.yaml"),
                    (f"logs/ablate_{arm}_train.log", f"{arm}/train.log")]:
        try:
            api.upload_file(path_or_fileobj=f, path_in_repo=dest, repo_id=R2, repo_type="model")
            print("file OK", dest)
        except Exception as e:
            print("file skip", f, e)
try:
    api.upload_file(path_or_fileobj="logs/ablate.log", path_in_repo="ablation_summary.log",
                    repo_id=R2, repo_type="model")
except Exception as e:
    print("file skip ablate.log", e)
print("ALL UPLOADS OK")
EOF
echo "HF UPLOAD DONE"
