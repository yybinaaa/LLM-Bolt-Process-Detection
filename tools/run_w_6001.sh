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
exec 9>"${TUV_GPU_LOCK:-$HOME/.cache/boltcheck-6001-gpu.lock}"
flock -n 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
    echo "GPU busy"; exit 3
fi
run() { "$py" -B -X utf8 tools/pilot_w.py "$@"; }
out=runs/three_stage/w-v1
case "$2" in
  check)
    "$py" -B tests/test_w.py
    run prepare "$size"
    run check "$size"
    for g in w1 w2; do
        if [[ ! -e "$out/smoke/fit/$size/$g/checkpoint-1/tuv-complete.json" ]]; then
            run smoke "$size" "$g" --stop
        fi
        run smoke "$size" "$g"
    done
    ;;
  formal)
    for g in w1 w2; do
        test -s "$out/smoke/fit/$size/$g/summary.json"
    done
    run check "$size"
    for g in w1 w2; do run train "$size" "$g"; done
    for g in w1 w2; do run select "$size" "$g"; done
    run report "$size"
    ;;
  *) exit 2 ;;
esac
