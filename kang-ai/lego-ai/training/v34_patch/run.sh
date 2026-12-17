#!/bin/bash
set -o pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HOME/lego-ai" || exit 1
if [[ -n "$VIRTUAL_ENV" || -n "$CONDA_PREFIX" ]]; then echo "Use the server system Python"; exit 2; fi
[[ -r scripts/setup_gpu.sh ]] || { echo "Missing scripts/setup_gpu.sh"; exit 2; }
source scripts/setup_gpu.sh || echo "[ENV] Checking GPU and libraries independently"
set -eo pipefail
cd "$HOME/lego-ai"
export CUDA_VISIBLE_DEVICES=GPU-4ca69042-f302-5514-3c1d-9d5035f5e481
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_TF=0 USE_TORCH=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1
mkdir -p results/v34_patch/logs
log="results/v34_patch/logs/$(date +%Y%m%d_%H%M%S)_$$.log"
echo "[LOG] $log"
if [ "$#" -eq 0 ]; then set -- check; fi
entry=main.py
if [ "$1" = predict ]; then entry=predict.py;shift;fi
python3 -u "$here/$entry" "$@" 2>&1 | tee "$log"
