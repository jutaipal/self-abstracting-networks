#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PYTHON="${PYTHON:-/opt/venv/bin/python3}"
PYTEST="${PYTEST:-/opt/venv/bin/pytest}"

echo "[1/5] Running H-ASA + bidirectional unit & regression test suite..."
"$PYTEST" tests/test_bidirectional_residual_hasa.py -v

echo "[2/5] Running full 9-regime x 7-arm x 5-seed matched-budget benchmark (315 runs)..."
"$PYTHON" benchmarks/bidirectional_neural_hasa/run_benchmark.py

echo "[3/5] Running Law-3 decoy-injection stress test and ESOL inspection..."
"$PYTHON" benchmarks/bidirectional_neural_hasa/run_targeted_diagnostics.py

echo "[4/5] Generating 300-DPI Nature-style figures..."
"$PYTHON" benchmarks/bidirectional_neural_hasa/make_figures.py

echo "[5/5] Building 4-page Human Research Brief PDF..."
"$PYTHON" benchmarks/bidirectional_neural_hasa/build_report_pdf.py

echo "All bidirectional neural residual H-ASA artifacts reproduced cleanly."
