#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
py="${TUV_PY:?}"
: "${HF_HUB_CACHE:?}"
size="$1"
case "$size" in 4b|1.7b) ;; *) exit 2 ;; esac
case "$2" in
  check|freeze)
    "$py" -B tests/test_y.py
    "$py" -B tools/pilot_ad.py "$2" "$size"
    ;;
  formal)
    exec 9>"${TUV_GPU_LOCK:-$HOME/.cache/boltcheck-6001-gpu.lock}"
    flock -n 9
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if echo "$pids" | grep -q '[0-9]'; then
        echo "GPU busy"; exit 3
    fi
    "$py" -B tools/pilot_ad.py run "$size"
    "$py" -B tools/pilot_ad.py audit "$size"
    ;;
  *) exit 2 ;;
esac
