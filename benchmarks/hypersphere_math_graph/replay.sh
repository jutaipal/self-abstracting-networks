#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4.16.0 Formal Proof Audit (13 Theorems, -DwarningAsError=true) ==="
(
  cd benchmarks/hypersphere_math_graph/proofs
  lean -DwarningAsError=true -o HypersphereSubtraction.olean HypersphereSubtraction.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f HypersphereSubtraction.olean
  cat verification.txt
)

echo "=== [2/4] Pytest Unit & Regression Suite (15 Tests) ==="
/opt/venv/bin/python3 -m pytest -v benchmarks/hypersphere_math_graph/test_hss_math_graph.py benchmarks/hasa_graphlang/test_hasa_graphlang.py

echo "=== [3/4] 6-Experiment Noisy Math <-> Graph Round-Trip Benchmark (5 Fresh Seeds) ==="
/opt/venv/bin/python3 benchmarks/hypersphere_math_graph/benchmark_hss_roundtrip.py

echo "=== [4/4] Rebuild 4-Page Nature-Style Report & Figures ==="
/opt/venv/bin/python3 benchmarks/hypersphere_math_graph/build_hss_pdf.py
echo "ALL VERIFIED."
