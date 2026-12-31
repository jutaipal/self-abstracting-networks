#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4.16.0 Formal Proof Audit (18 Writer-Reader Loop Theorems: v1/v2 + v3) ==="
(
  cd benchmarks/writer_reader_loops/proofs
  lean -DwarningAsError=true -o WriterReaderLoops.olean WriterReaderLoops.lean
  lean -DwarningAsError=true -o WriterReaderV3.olean WriterReaderV3.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  {
    lean --version
    echo "PASS: WriterReaderLoops.lean (10 thms) + WriterReaderV3.lean (8 thms), 0 sorry"
    LEAN_PATH=. lean Audit.lean
    LEAN_PATH=. lean AuditV3.lean
  } > verification_v3.txt
  rm -f WriterReaderLoops.olean WriterReaderV3.olean
  cat verification_v3.txt
)

echo "=== [2/4] Full Pytest Suite (32 Tests Across All 5 Research Modules) ==="
/opt/venv/bin/python3 -m pytest -v \
  benchmarks/writer_reader_loops/test_writer_reader_loops.py \
  benchmarks/writer_reader_loops/test_writer_reader_v3.py \
  benchmarks/reasoning_blocked_discovery/test_reasoning_blocked.py \
  benchmarks/hypersphere_math_graph/test_hss_math_graph.py \
  benchmarks/hasa_graphlang/test_hasa_graphlang.py

echo "=== [3/4] 5-Seed Writer-Reader Loop Benchmarks (v1/v2 + v3 16-Model & Self-Auditor) ==="
/opt/venv/bin/python3 benchmarks/writer_reader_loops/benchmark_writer_reader_loops.py
/opt/venv/bin/python3 benchmarks/writer_reader_loops/benchmark_writer_reader_v3.py

echo "=== [4/4] Rebuild Both 4-Page Nature-Style PDF Reports & Figures ==="
/opt/venv/bin/python3 benchmarks/writer_reader_loops/build_loops_pdf.py
/opt/venv/bin/python3 benchmarks/writer_reader_loops/build_v3_pdf.py
echo "ALL VERIFIED."
