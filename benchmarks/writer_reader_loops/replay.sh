#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4.16.0 Formal Proof Audit (10 Writer-Reader Loop Theorems) ==="
(
  cd benchmarks/writer_reader_loops/proofs
  lean -DwarningAsError=true -o WriterReaderLoops.olean WriterReaderLoops.lean
  LEAN_PATH=. lean Audit.lean > verification.txt
  rm -f WriterReaderLoops.olean
  cat verification.txt
)

echo "=== [2/4] Full Pytest Suite (25 Tests Across All 4 Research Modules) ==="
/opt/venv/bin/python3 -m pytest -v \
  benchmarks/writer_reader_loops/test_writer_reader_loops.py \
  benchmarks/reasoning_blocked_discovery/test_reasoning_blocked.py \
  benchmarks/hypersphere_math_graph/test_hss_math_graph.py \
  benchmarks/hasa_graphlang/test_hasa_graphlang.py

echo "=== [3/4] 5-Seed 12-Model x 8-Hop Writer-Reader Loop Benchmark ==="
/opt/venv/bin/python3 benchmarks/writer_reader_loops/benchmark_writer_reader_loops.py

echo "=== [4/4] Rebuild 4-Page Nature-Style PDF Report & Figures ==="
/opt/venv/bin/python3 benchmarks/writer_reader_loops/build_loops_pdf.py
echo "ALL VERIFIED."
