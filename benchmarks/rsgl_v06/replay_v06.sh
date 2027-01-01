#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/3] Lean 4.16.0 Verification (RSGL v0.6: Thms 65-71 -> 114 Total) ==="
LEAN="${LEAN_BIN:-/home/agy/.elan/toolchains/leanprover--lean4---v4.16.0/bin/lean}"
(
  cd benchmarks/rsgl_v06/proofs
  "$LEAN" -DwarningAsError=true -o RSGLv06Theory.olean RSGLv06Theory.lean
  LEAN_PATH=. "$LEAN" -DwarningAsError=true AuditRSGLv06.lean | tee verification_rsgl_v06.txt
  rm -f RSGLv06Theory.olean
)

echo "=== [2/3] Full 5-Seed RSGL v0.6 Benchmark ==="
python3 benchmarks/rsgl_v06/benchmark_rsgl_v06.py

echo "=== [3/3] Regression Suite Across RSGL v0.2..v0.6 ==="
pytest -q \
  benchmarks/rsgl_v06/test_rsgl_v06.py \
  benchmarks/rsgl_v05/test_rsgl_v05.py \
  benchmarks/rsgl_v04/test_rsgl_v04.py \
  benchmarks/rsgl_v03/test_rsgl_v03.py \
  benchmarks/rsgl_v02/test_rsgl_v02.py

echo "=== RSGL v0.6 Replay Complete ==="
