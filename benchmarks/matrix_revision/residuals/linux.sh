#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="${PYTHON:-python3}"
out="${MATRIX_OUT:-$HOME/matrix-residuals-11001}"
workers="${MATRIX_WORKERS:-8}"
case "${1:-}" in
    --partial) exec "$py" -u linux_run.py --out "$out" --partial ;;
    --smoke) exec "$py" -u linux_run.py --out "$out-smoke" --workers 2 --smoke ;;
    "") ;;
    *) echo 'Usage: bash linux.sh [--partial|--smoke]' >&2; exit 2 ;;
esac
"$py" -c 'import torch, numpy, sys; print(sys.executable, torch.__version__, numpy.__version__)'
"$py" -m unittest -q test_matrices test_linux
exec "$py" -u linux_run.py --workers "$workers" --out "$out"
