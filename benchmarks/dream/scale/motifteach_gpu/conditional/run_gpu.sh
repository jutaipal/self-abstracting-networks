#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 ]]; then echo "usage: run_gpu.sh OUT [run.py flags]" >&2; exit 2; fi
out="$1"; shift
parent="$(realpath ../../motifteach_pilot)"
if [[ ! -f "$parent/scaled.npz" || ! -f "$parent/motifteach/teach.py" ]]; then
    (cd "$parent"; bash fetch_inputs.sh)
fi
export OPENBLAS_NUM_THREADS=1
python -u run.py --parent "$parent" --out "$out" --device cuda "$@"
python -u summarize.py "$out"
python -u ../package_results.py --run "$out"
