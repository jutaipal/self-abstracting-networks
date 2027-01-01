#!/usr/bin/env bash
# Run with nohup bash replay.sh >replay.log 2>&1 in a clean checkout.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cache="$(mktemp -d)"
echo "Checkpoints in $cache"
nohup python -u fit.py "$cache"
nohup python -u freeze.py
nohup python -u evaluate.py "$cache"
nohup python -u fit.py "$cache/replay" --replay
nohup python -u followup.py "$cache"
nohup python -m unittest -v test_quantity.py
nohup python -u weights.py --export "$cache"
nohup python -u check.py
(cd ../../.. && nohup python -m unittest discover -s tests -p 'test_urhasa*.py')
