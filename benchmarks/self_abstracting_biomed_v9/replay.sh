#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PY="${PYTHON:-/opt/venv/bin/python3}"

echo "[1/4] Running full self-abstracting-biomed-v9 benchmark (Exp 1 + Exp 2 + Exp 3)..."
"$PY" benchmarks/self_abstracting_biomed_v9/run_biomed_v9_benchmark.py

echo "[2/4] Running pytest anti-leakage & numerical equivalence suite..."
"$PY" -m pytest -q benchmarks/self_abstracting_biomed_v9/test_biomed_v9.py

echo "[3/4] Generating 300-DPI publication figures..."
"$PY" benchmarks/self_abstracting_biomed_v9/make_figures.py

echo "[4/4] Building 4-page Nature-style PDF report..."
"$PY" benchmarks/self_abstracting_biomed_v9/build_report_pdf.py

echo "Replay complete! Artifacts ready in benchmarks/self_abstracting_biomed_v9/"
