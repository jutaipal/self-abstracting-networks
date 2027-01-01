#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON="${PYTHON:-/opt/venv/bin/python3}"
PYTEST="${PYTEST:-/opt/venv/bin/pytest}"

echo "[1/4] Running LangV4 full benchmark suite (Frontiers 1-4)..."
"$PYTHON" benchmarks/self_abstracting_lang_v4/run_lang_v4_benchmark.py

echo "[2/4] Running full 20-test regression & verification suite..."
"$PYTEST" -v \
  benchmarks/self_abstracting_lang_v4/test_lang_v4.py \
  benchmarks/self_abstracting_lang_v3/test_lang_v3.py \
  benchmarks/self_abstracting_lang_v2/test_lang_v2.py \
  benchmarks/adaptive_recursive_sgl/test_adaptive_recursive_sgl.py \
  benchmarks/self_abstracting_graph_language/test_self_abstracting_graph_language.py

echo "[3/4] Regenerating 300-DPI figures..."
"$PYTHON" benchmarks/self_abstracting_lang_v4/make_figures.py

echo "[4/4] Rebuilding 4-page PDF report..."
"$PYTHON" benchmarks/self_abstracting_lang_v4/build_report_pdf.py

echo "Done! Artifacts verified in benchmarks/self_abstracting_lang_v4/"
