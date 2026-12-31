#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "[1/5] Verifying Lean 4.16.0 proofs & axiom audit (0 sorry, -DwarningAsError=true)..."
export PATH="$HOME/.elan/bin:$PATH"
(
  cd benchmarks/cycle_witness_correction/proofs
  lean -DwarningAsError=true -o CycleWitnessGeneralization.olean CycleWitnessGeneralization.lean
  LEAN_PATH=. lean Audit.lean
)

echo "[2/5] Reproducing Astra's finite_hasa/check_finite.py..."
diff -u benchmarks/granularity_abstraction/finite_hasa/checks.txt <(/opt/venv/bin/python3 benchmarks/granularity_abstraction/finite_hasa/check_finite.py)

echo "[3/5] Running all pytest suites (cycle_witness + granularity + graph_rule_learner)..."
/opt/venv/bin/pytest -v \
  benchmarks/cycle_witness_correction/test_cycle_witness.py \
  benchmarks/granularity_abstraction/test_granularity_abstraction.py \
  benchmarks/graph_rule_learner/test_graph_rule_learner.py

echo "[4/5] Running Track I, Track II, and Track III discriminating experiments..."
/opt/venv/bin/python3 benchmarks/cycle_witness_correction/track1_difference_experiments.py
/opt/venv/bin/python3 benchmarks/cycle_witness_correction/track2_compgraph_and_meta.py

echo "[5/5] Rebuilding 300-DPI figures and 4-page Nature-style PDF report..."
/opt/venv/bin/python3 benchmarks/cycle_witness_correction/build_cycle_witness_pdf.py
echo "Done."
