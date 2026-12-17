#!/usr/bin/bash
cd "$HOME/lego-ai" || exit 1
umask 077
export RIBOO_PRE_GPU_LD="${LD_LIBRARY_PATH-}"
gpu_uuid="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" || exit 1
[[ "$gpu_uuid" =~ ^GPU-[0-9A-Fa-f-]+$ ]] || exit 1
export CUDA_VISIBLE_DEVICES="$gpu_uuid" RIBOO_GPU_UUID="$gpu_uuid"
export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 USE_TORCH=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# Existing launcher provides the CUDA shared library search path.
# Its own GPU-count check may see both GPUs. Enforce isolation again before loading PyTorch.
if ! source scripts/setup_gpu.sh; then
    echo "GPU setup returned nonzero. Reapplying GPU 1 UUID before the worker's own device check." >&2
fi
cd "$HOME/lego-ai" || exit 1
export CUDA_VISIBLE_DEVICES="$gpu_uuid" RIBOO_GPU_UUID="$gpu_uuid"
exec /usr/bin/python3 -B -u service/v5/camera-r3/photo.py

