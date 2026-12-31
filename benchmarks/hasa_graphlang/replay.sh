#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/.elan/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$REPO_ROOT/benchmarks/hasa_graphlang"

echo "=== 1. Lean 4.16.0 Proof Compilation & Axiom Audit ==="
(
  cd "$DIR/proofs"
  lean -DwarningAsError=true -o GraphLangSoundness.olean GraphLangSoundness.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f GraphLangSoundness.olean
  cat verification.txt
)

echo "=== 2. GraphLang Unit Tests (Parser, Types, Equivariance, Batch Indep., Oscillation, RTX 3060) ==="
cd "$REPO_ROOT"
/opt/venv/bin/python3 -m pytest -v "$DIR/test_hasa_graphlang.py"

echo "=== 3. Full HASA Recursive Tower (L0->L1->L2) + 12-Task 5-Seed Benchmark + DAG Scaling ==="
/opt/venv/bin/python3 "$DIR/benchmark_hasa_graphlang.py"

echo "=== 4. Build 300-DPI Figures & 4-Page PDF Report ==="
/opt/venv/bin/python3 "$DIR/build_graphlang_pdf.py"
echo "=== Replay Complete ==="
