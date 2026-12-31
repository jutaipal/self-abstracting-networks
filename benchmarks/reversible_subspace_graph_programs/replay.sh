#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/.elan/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$REPO_ROOT/benchmarks/reversible_subspace_graph_programs"

echo "=== 1. Lean 4.16.0 Proof Compilation & Axiom Audit ==="
(
  cd "$DIR/proofs"
  lean -DwarningAsError=true -o SubspaceAndBatchBounds.olean SubspaceAndBatchBounds.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f SubspaceAndBatchBounds.olean
  cat verification.txt
)

echo "=== 2. Unit Tests (Reversibility, Hadamard Invariance, Batch Independence, GPU Replay) ==="
cd "$REPO_ROOT"
/opt/venv/bin/pytest -v "$DIR/test_reversible_and_gpu.py"

echo "=== 3. Part A: Reversible Subspace Reopening, Partial-Overlap Geometry & Active Rare Sweep ==="
/opt/venv/bin/python3 "$DIR/subspace_reopening.py"

echo "=== 4. Part B: RTX 3060 GPU-Batched Graph Program Synthesis (Replay Audit + Paired 2x2) ==="
/opt/venv/bin/python3 "$DIR/gpu_graph_synthesis.py"

echo "=== 5. Build 300-DPI Figures & 4-Page PDF Report ==="
/opt/venv/bin/python3 "$DIR/build_report_pdf.py"
echo "=== Replay Complete ==="
