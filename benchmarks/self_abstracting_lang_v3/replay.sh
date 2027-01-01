#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PY="${PYTHON:-/opt/venv/bin/python3}"

echo "=== 1/4: LangV3 Exp 1 (Walls A & C, 10 Tasks) & Exp 2 (Zero-Setup Lifelong Online) on GPU ==="
"$PY" run_lang_v3_benchmark.py

echo "=== 2/4: Pytest Verification (17 tests across V3 + V2 + Adaptive + Prior SGL) ==="
(cd ../.. && "$PY" -m pytest -v benchmarks/self_abstracting_lang_v3/test_lang_v3.py benchmarks/self_abstracting_lang_v2/test_lang_v2.py benchmarks/adaptive_recursive_sgl/test_adaptive_recursive_sgl.py benchmarks/self_abstracting_graph_language/test_self_abstracting_graph_language.py)

echo "=== 3/4: 300-DPI Figures ==="
"$PY" make_figures.py

echo "=== 4/4: 4-Page Scientific Report PDF ==="
"$PY" build_report_pdf.py

echo "=== Replay complete ==="
