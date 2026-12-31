#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

"$PYTHON" -m pytest tests/test_fhs.py -v
"$PYTHON" benchmarks/functional_hypersphere/run_experiments.py \
  --seeds 5 \
  --out benchmarks/functional_hypersphere/results
"$PYTHON" benchmarks/functional_hypersphere/make_figures_and_pdf.py \
  --results benchmarks/functional_hypersphere/results/fhs_benchmark_results.json \
  --out benchmarks/functional_hypersphere
