#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results
for task in fit evaluate transfer followup replicas one; do
    nohup python -u "$task.py"
done
nohup python -m unittest -v test_loop
(cd ../../.. && nohup python -m unittest discover -s tests -p 'test_urhasa*.py')
(cd ../../.. && nohup python -m pytest -q tests/test_red_plenty_hasa.py tests/test_semantic_composer.py)
