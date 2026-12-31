#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4.16.0 Formal Proof Audit (8 Reasoning-Obstruction Theorems) ==="
(
  cd benchmarks/reasoning_blocked_discovery/proofs
  lean -DwarningAsError=true -o ReasoningObstructions.olean ReasoningObstructions.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f ReasoningObstructions.olean
  cat verification.txt
)

echo "=== [2/4] Full Pytest Suite (19 Tests across Reasoning-Blocked + HSS + GraphLang) ==="
/opt/venv/bin/python3 -m pytest -v \
  benchmarks/reasoning_blocked_discovery/test_reasoning_blocked.py \
  benchmarks/hypersphere_math_graph/test_hss_math_graph.py \
  benchmarks/hasa_graphlang/test_hasa_graphlang.py

echo "=== [3/4] 5-Seed Reasoning-Blocked Discovery Benchmark ==="
/opt/venv/bin/python3 benchmarks/reasoning_blocked_discovery/benchmark_reasoning_blocked.py

echo "=== [4/4] Rebuild 4-Page Nature-Style PDF Report & Figures ==="
/opt/venv/bin/python3 benchmarks/reasoning_blocked_discovery/build_reasoning_pdf.py
echo "ALL VERIFIED."
