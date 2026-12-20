#!/usr/bin/env bash
set -euo pipefail

size="$1"
case "$size" in 4b|1.7b) ;; *) echo "Expected 4b or 1.7b" >&2; exit 2 ;; esac
py="${TUV_PY:?Set TUV_PY to the existing training Python}"
: "${HF_HUB_CACHE:?Set HF_HUB_CACHE to the verified local cache}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
ulimit -c 0
cd "$(dirname "$0")/.."
out="runs/three_stage/tuv-v1"
exec 9>"${TUV_GPU_LOCK:-$HOME/.cache/boltcheck-6001-gpu.lock}"
flock -n 9

for group in t u v; do
    printf '\n== %s %s TRAIN ==\n' "$size" "$group"
    "$py" -B -X utf8 tools/tuv_fit.py train --size "$size" --group "$group" --resume
    printf '\n== %s %s SELECT ==\n' "$size" "$group"
    "$py" -B -X utf8 tools/tuv_eval.py select --size "$size" --setting "$group"
done

for setting in b0 b0-u t u v; do
    printf '\n== %s %s EVALUATE ==\n' "$size" "$setting"
    "$py" -B -X utf8 tools/tuv_eval.py evaluate --size "$size" --setting "$setting"
done
"$py" -B -X utf8 tools/tuv_eval.py report --out "$out"
