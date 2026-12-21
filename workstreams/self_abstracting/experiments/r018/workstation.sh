#!/usr/bin/env bash
# Invoke from a clone with nohup bash .../workstation.sh > r018.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${OUT:-r018_workstation}"
bash run.sh "$out" --second --seed "${SEED:-18200}" --count "${COUNT:-128}" --sizes 256 512 1024
python -u audit.py "$out"
printf 'Finished %s/%s\n' "$PWD" "$out"
