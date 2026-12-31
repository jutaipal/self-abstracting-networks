#!/usr/bin/env bash
set -euo pipefail
# Reproducible end-to-end replay for Granularity of Abstraction & Dark-Valley Discovery.
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
cd "$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 benchmarks/granularity_abstraction/test_granularity_abstraction.py
python3 benchmarks/granularity_abstraction/pilot_dark_valleys.py
python3 benchmarks/granularity_abstraction/run_granularity_benchmark.py
python3 benchmarks/granularity_abstraction/build_granularity_pdf.py
