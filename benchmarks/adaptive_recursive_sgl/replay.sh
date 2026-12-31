#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PY="${PYTHON:-/opt/venv/bin/python3}"

echo "=== 1/5: Track 1 — Hypersphere Subtraction Study (6 regimes x 5 seeds, GPU) ==="
"$PY" hypersphere_study.py

echo "=== 2/5: Track 2 & Track 3 — Learnable Meta-Rules + Adaptive 5-Action Director (GPU) ==="
"$PY" run_adaptive_benchmark.py

echo "=== 3/5: Pytest Verification (Adaptive SGL + Prior SGL Regression Check) ==="
(cd ../.. && "$PY" -m pytest -v benchmarks/adaptive_recursive_sgl/test_adaptive_recursive_sgl.py benchmarks/self_abstracting_graph_language/test_self_abstracting_graph_language.py)

echo "=== 4/5: 300-DPI Figures ==="
"$PY" make_figures.py

echo "=== 5/5: 4-Page Scientific Report PDF ==="
"$PY" build_report_pdf.py

echo "=== Replay complete ==="
