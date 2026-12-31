#!/usr/bin/env bash
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$THIS_DIR/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-/opt/venv/bin/python3}"
PYTEST="${PYTEST:-/opt/venv/bin/pytest}"

echo "[1/4] Running unit & reversibility tests..."
"$PYTEST" benchmarks/self_abstracting_graph_language/test_self_abstracting_graph_language.py -v

echo "[2/4] Running 5-seed controlled GPU benchmark (language vs search vs compute vs hypersphere)..."
"$PYTHON" benchmarks/self_abstracting_graph_language/run_language_benchmark.py

echo "[3/4] Generating 300-DPI Nature-style figures..."
"$PYTHON" benchmarks/self_abstracting_graph_language/make_figures.py

echo "[4/4] Building 4-page Human Research Brief PDF..."
"$PYTHON" benchmarks/self_abstracting_graph_language/build_report_pdf.py

echo "All self-abstracting graph language artifacts reproduced cleanly."
