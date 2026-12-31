#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/.elan/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$REPO_ROOT/benchmarks/hasa_graphlang"

echo "=== 1. Lean 4.16.0 Proof Compilation & Axiom Audit (21 Theorems, 0 sorry) ==="
(
  cd "$DIR/proofs"
  lean -DwarningAsError=true -o GraphLangSoundness.olean GraphLangSoundness.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f GraphLangSoundness.olean
  lean -DwarningAsError=true -o GraphLangV2Theorems.olean GraphLangV2Theorems.lean
  LEAN_PATH=. lean AuditV2.lean > verification_v2.txt
  rm -f GraphLangV2Theorems.olean
  cat verification.txt
  cat verification_v2.txt
)

echo "=== 2. GraphLang Unit Tests (8/8: Parser, Types, Equivariance, Batch Indep., Floyd, Neg-Cycle, Triple, VM) ==="
cd "$REPO_ROOT"
/opt/venv/bin/python3 -m pytest -v "$DIR/test_hasa_graphlang.py"

echo "=== 3. Full HASA Recursive Tower v1 (12 Held-Out Tasks x 5 Fresh Seeds) ==="
/opt/venv/bin/python3 "$DIR/benchmark_hasa_graphlang.py"

echo "=== 4. GraphLang v2 Wall-Breaking Suite (Op-Fused VM, Pure Anti-Unification, U6-U8, N3, G1+Probe) ==="
/opt/venv/bin/python3 "$DIR/benchmark_v2_walls.py"

echo "=== 5. Build 300-DPI Figures & 4-Page PDF Report ==="
/opt/venv/bin/python3 "$DIR/build_graphlang_pdf.py"
echo "=== Replay Complete ==="
