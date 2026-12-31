#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "[1/4] Verifying Lean 4 formalization (zero sorry)..."
export PATH="$HOME/.elan/bin:$PATH"
lean benchmarks/abstraction_retention/proofs/AbstractionRetentionTheory.lean

echo "[2/4] Running all unit tests (granularity + graph_rule_learner + abstraction_retention)..."
/opt/venv/bin/pytest -v \
  benchmarks/granularity_abstraction/test_granularity_abstraction.py \
  benchmarks/graph_rule_learner/test_graph_rule_learner.py \
  benchmarks/abstraction_retention/test_abstraction_retention.py

echo "[3/4] Running full 4-phase multi-seed retention benchmark..."
/opt/venv/bin/python3 -u benchmarks/abstraction_retention/run_retention_benchmark.py

echo "[4/4] Rebuilding 300-DPI figures and 4-page Nature-style PDF report..."
/opt/venv/bin/python3 benchmarks/abstraction_retention/build_retention_pdf.py
echo "Done."
