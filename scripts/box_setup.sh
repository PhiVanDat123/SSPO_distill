#!/bin/bash
# One-time environment setup on the box (python 3.10 venv via uv).
set -euo pipefail
cd /workspace/SSPO_distill
export UV_HTTP_TIMEOUT=1800

uv venv .venv --python 3.10 --seed --clear
source .venv/bin/activate

# torch first; the PyPI linux build of 2.5.1 is already cu124
uv pip install "torch==2.5.1"

# everything else except the editable llamafactory (we run the vendored src_sspo directly)
grep -vE "^(-e |torch==)" requirements.txt > /tmp/reqs.txt
uv pip install -r /tmp/reqs.txt

# Qwen3 needs transformers >= 4.51 (requirements pin 4.46.1 predates Qwen3)
uv pip install "transformers==4.51.3" hf_transfer

# flash-attention prebuilt wheel for torch 2.5 / cu12 / py310; sdpa fallback if it fails
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
  || echo "WARN: flash-attn install failed -> flash_attn:auto will fall back to sdpa"

python - <<'EOF'
import torch, transformers, trl, peft, datasets, accelerate
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| ngpu", torch.cuda.device_count())
print("transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception as e:
    print("flash_attn unavailable:", e)
from transformers import AutoConfig
print("qwen3 supported:", AutoConfig.for_model("qwen3").model_type)
EOF
echo "SETUP DONE"
