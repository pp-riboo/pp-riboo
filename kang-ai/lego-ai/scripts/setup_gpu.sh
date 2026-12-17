#!/bin/bash

# NVIDIA CUDA 라이브러리 경로 설정
NVIDIA_LIBS=$(find \
    /usr/local/lib/python3.9/site-packages/nvidia \
    /usr/local/lib64/python3.9/site-packages/nvidia \
    -type d -name lib 2>/dev/null \
    | sort -u | paste -sd ':' -)

if [ -z "$NVIDIA_LIBS" ]; then
    echo "ERROR: NVIDIA library paths not found"
    return 1 2>/dev/null || exit 1
fi

export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 우리 팀 할당 GPU 설정
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

echo "========================================"
echo "LEGO AI GPU ENVIRONMENT"
echo "========================================"
echo "Physical GPU: 1"
echo "Logical GPU : cuda:0"

# GPU 및 PyTorch 환경 확인
python3 - <<'PY'
import torch
import torchvision

assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "Invalid GPU count"

print("PyTorch     :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("CUDA        :", torch.version.cuda)
print("GPU         :", torch.cuda.get_device_name(0))
print("GPU setup   : PASS")
PY