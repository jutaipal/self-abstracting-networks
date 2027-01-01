#!/usr/bin/env bash
# From the repository root, pass a fresh output directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=benchmarks/urhasa/single_cell_clock
out=${1:?supply a new output directory}
mkdir "$out"
python3 "$d/fit.py" "$out/freeze"
python3 "$d/score.py" "$out/freeze" "$out/results"
python3 "$d/checks.py" "$out/results"
python3 "$d/audit.py" "$out/freeze" "$out/results"
python3 "$d/effects.py" "$out/freeze" "$out/results"
(cd "$out/freeze"; sha256sum -c -) < "$d/checkpoints.sha256"
for f in "$d"/results/*; do cmp "$f" "$out/results/${f##*/}"; done
echo 'All prediction hashes and result files match.'
