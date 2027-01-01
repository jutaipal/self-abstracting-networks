#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Verifying 7 Lean 4.16.0 RSGL v0.4 Theorems (100 Total!) ==="
LEAN_BIN="${LEAN_BIN:-/home/agy/.elan/toolchains/leanprover--lean4---v4.16.0/bin/lean}"
if [ -x "$LEAN_BIN" ]; then
  (
    cd benchmarks/rsgl_v04/proofs
    "$LEAN_BIN" -DwarningAsError=true -o RSGLv04Theory.olean RSGLv04Theory.lean
    LEAN_PATH=. "$LEAN_BIN" -DwarningAsError=true AuditRSGLv04.lean > verification_rsgl_v04.txt
    rm -f RSGLv04Theory.olean
    cat verification_rsgl_v04.txt
  )
else
  echo "Lean 4 binary not found at $LEAN_BIN"
fi

echo "=== 2. Running Full 5-Seed RSGL v0.4 Benchmark Suite ==="
python3 benchmarks/rsgl_v04/benchmark_rsgl_v04.py

echo "=== 3. Rebuilding 4-Page Scientific Report PDF ==="
python3 benchmarks/rsgl_v04/build_rsgl_v04_pdf.py

echo "=== 4. Running RSGL v0.4, v0.3, v0.2 & v0.1 Pytest Suites ==="
pytest -v benchmarks/rsgl_v04/test_rsgl_v04.py benchmarks/rsgl_v03/test_rsgl_v03.py benchmarks/rsgl_v02/test_rsgl_v02.py benchmarks/recursive_sgl_meta/test_rsgl_meta.py

echo "=== RSGL v0.4 Replay Complete ==="
