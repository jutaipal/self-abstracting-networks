#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
workers="${FOG_WORKERS:-8}"
out="${FOG_OUT:-linux_fog_3001}"
python -m unittest -q test_fog
python -u fog_run.py --sweep --first 3001 --seeds 60 --workers "$workers" --out "$out"
python fog_report.py "$out"
