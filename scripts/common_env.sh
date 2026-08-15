# Shared environment for SSPO runs on the H200 box. Source from repo root.
export HF_HOME=/workspace/.hf_home
# hf_transfer errored on this box's network; plain downloads are reliable
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
export PYTHONPATH=/workspace/SSPO_distill/src_sspo
export DISABLE_VERSION_CHECK=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
# Deliberately NOT set (debug flags from README that cripple speed):
#   NCCL_P2P_DISABLE / NCCL_IB_DISABLE (would bypass NVLink)
#   CUDA_LAUNCH_BLOCKING / TORCH_USE_CUDA_DSA (serialize every kernel launch)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
