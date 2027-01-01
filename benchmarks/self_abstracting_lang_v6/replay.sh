#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON="${PYTHON:-/opt/venv/bin/python3}"
PYTEST="${PYTEST:-/opt/venv/bin/pytest}"

echo "[1/4] Running LangV6 full GPU benchmark (Walls 1-3)..."
"$PYTHON" benchmarks/self_abstracting_lang_v6/run_lang_v6_benchmark.py

echo "[2/4] Running LangV6 verification pytest suite..."
"$PYTEST" -v benchmarks/self_abstracting_lang_v6/test_lang_v6.py

echo "[3/4] Regenerating 300-DPI figures..."
"$PYTHON" benchmarks/self_abstracting_lang_v6/make_figures.py

echo "[4/4] Rebuilding 4-page PDF report..."
"$PYTHON" benchmarks/self_abstracting_lang_v6/build_report_pdf.py

echo "Done! Verified artifacts in benchmarks/self_abstracting_lang_v6/"
