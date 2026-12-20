#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
out="${CREDIT_OUT:-linux_5101}"
workers="${CREDIT_WORKERS:-8}"
if [[ "${1:-}" == "--partial" ]]; then
    exec python report.py "$out" --partial
fi
if [[ $# != 0 ]]; then echo 'Usage: bash linux.sh [--partial]' >&2; exit 2; fi
(cd .. && python -m unittest -q test_fog)
python -m unittest -q test_credit
python -u run.py --workers "$workers" --out "$out"
python report.py "$out"
