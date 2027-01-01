#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Verifying 7 Lean 4.16.0 RSGL v0.5 Theorems (107 Total!) ==="
LEAN_BIN="${LEAN_BIN:-/home/agy/.elan/toolchains/leanprover--lean4---v4.16.0/bin/lean}"
if [ -x "$LEAN_BIN" ]; then
  (
    cd benchmarks/rsgl_v05/proofs
    "$LEAN_BIN" -DwarningAsError=true -o RSGLv05Theory.olean RSGLv05Theory.lean
    LEAN_PATH=. "$LEAN_BIN" -DwarningAsError=true AuditRSGLv05.lean > verification_rsgl_v05.txt
    rm -f RSGLv05Theory.olean
    cat verification_rsgl_v05.txt
  )
else
  echo "Lean 4 binary not found at $LEAN_BIN"
fi

echo "=== 2. Running Full RSGL v0.5 Benchmark Suite (Theory + Real MegaScale + ISCAS-85) ==="
python3 benchmarks/rsgl_v05/benchmark_rsgl_v05.py

echo "=== 3. Rebuilding 4-Page Scientific Report PDF ==="
python3 benchmarks/rsgl_v05/build_rsgl_v05_pdf.py

echo "=== 4. Running Full RSGL v0.5..v0.1 Pytest Suite (18 Tests) ==="
pytest -v benchmarks/rsgl_v05/test_rsgl_v05.py benchmarks/rsgl_v04/test_rsgl_v04.py benchmarks/rsgl_v03/test_rsgl_v03.py benchmarks/rsgl_v02/test_rsgl_v02.py benchmarks/recursive_sgl_meta/test_rsgl_meta.py

echo "=== RSGL v0.5 Replay Complete ==="
