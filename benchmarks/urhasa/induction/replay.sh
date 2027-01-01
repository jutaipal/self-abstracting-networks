#!/usr/bin/env bash
# Use a clean checkout. This regenerates results including wall times.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nohup python -u neural.py
nohup python -u freeze.py
nohup python -u score.py
nohup python -u challenge.py
nohup python -u verify.py
nohup python -m unittest -v test_induction.py
(cd ../../.. && nohup python -m unittest discover -s tests -p 'test_urhasa*.py')
