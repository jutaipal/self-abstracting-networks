#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4.16.0 Formal Proof Audit (8 New RSGL Theorems; 79 Total, 0 sorry) ==="
(
  cd benchmarks/recursive_sgl_meta/proofs
  lean --version
  lean -DwarningAsError=true -o RecursiveSGLTheory.olean RecursiveSGLTheory.lean
  LEAN_PATH=. lean AuditRSGL.lean > verification_rsgl.txt
  rm -f RecursiveSGLTheory.olean
  cat verification_rsgl.txt
)

echo "=== [2/4] Pytest Verification (RSGL + Prior Regression Suites) ==="
/opt/venv/bin/python3 -m pytest -v \
  benchmarks/recursive_sgl_meta/test_rsgl_meta.py \
  benchmarks/writer_reader_loops/test_writer_reader_loops.py \
  benchmarks/writer_reader_loops/test_writer_reader_v3.py \
  benchmarks/writer_reader_loops/test_noise_theory_v4.py

echo "=== [3/4] 5-Seed Hypersphere Revisit + All-In RSGL Benchmark ==="
/opt/venv/bin/python3 benchmarks/recursive_sgl_meta/benchmark_rsgl_meta.py

echo "=== [4/4] Rebuild 4-Page Visually Verified PDF Report & Figures ==="
/opt/venv/bin/python3 benchmarks/recursive_sgl_meta/build_rsgl_pdf.py
echo "ALL VERIFIED."
