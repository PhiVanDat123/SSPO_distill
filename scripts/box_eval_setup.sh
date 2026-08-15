#!/bin/bash
# One-time setup of the benchmark environment (SEPARATE venv — vllm needs newer torch than training env).
set -euo pipefail
cd /workspace/SSPO_distill
export UV_HTTP_TIMEOUT=1800

uv venv .venv-eval --python 3.12 --seed --clear
source .venv-eval/bin/activate
uv pip install "lm_eval[vllm]"
python -c "import lm_eval, vllm, torch; print('lm_eval', lm_eval.__version__, '| vllm', vllm.__version__, '| torch', torch.__version__)"
echo "EVAL SETUP DONE"
