#!/bin/bash
set -o pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/lego-ai" || exit 1
test -r "$here/../v34_patch/engine.py" || { echo "Keep training/v34_patch installed alongside v34_dual"; exit 1; }
source scripts/setup_gpu.sh || { echo "Check scripts/setup_gpu.sh"; exit 1; }
set -eo pipefail
cd "$HOME/lego-ai"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_TF=0 USE_TORCH=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/v34_dual/logs
log="results/v34_dual/logs/$(date +%Y%m%d_%H%M%S)_$$.log"
if [ "$#" -eq 0 ]; then set -- check; fi
echo "[LOG] $log"
python3 -u "$here/dual.py" "$@" 2>&1 | tee "$log"
