#!/bin/bash
# Builds .venv-vllm: the training stack plus a colocatable vLLM.
# CPU/disk only — safe to run while training occupies the GPUs.
# Pins: vllm 0.9.1 (brings torch 2.7.0; first vLLM line that both knows Qwen3 and
# accepts transformers 4.51.x) with the .venv training pins on top.
set -uo pipefail
cd /workspace/SSPO_distill

python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
pip install --upgrade pip wheel setuptools
pip install vllm==0.9.1
# reassert the training pins (vllm may have floated some of them)
pip install transformers==4.51.3 trl==0.9.6 accelerate==1.0.1 datasets==3.1.0 \
    peft==0.12.0 einops==0.8.0 sentencepiece==0.2.0 tiktoken==0.8.0 scipy==1.13.1 matplotlib
# scipy pinned: newer scipy builds assume numpy>=2 (np.long) but this stack resolves numpy 1.26
# optional: flash-attn for the HF-side training forwards (vllm has its own kernels).
# Wheel first; else a CPU-capped source build; sdpa fallback is acceptable.
pip install flash-attn --only-binary :all: 2>/dev/null \
  || MAX_JOBS=16 pip install flash-attn --no-build-isolation --no-cache-dir \
  || echo "FLASH_ATTN_SKIPPED (sdpa fallback)"

python - <<'EOF'
import torch, vllm, trl, transformers, datasets, accelerate, peft
print("torch", torch.__version__)
print("vllm", vllm.__version__)
print("trl", trl.__version__)
print("transformers", transformers.__version__)
EOF

# import canary for the vendored trainer stack (CPU-only), under the same env as real launches
source scripts/common_env.sh
python -c "from llamafactory.train.tuner import run_exp; print('LLAMAFACTORY IMPORTS OK')" || { echo "CANARY FAILED"; exit 1; }
echo "VLLM VENV SETUP DONE"
