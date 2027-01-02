#!/usr/bin/env bash
# Run from the SAN root with a panel directory prepared as in README.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=benchmarks/urhasa/multiome_clock
w=${1:?supply directory containing panel}
out=${2:?supply a new output directory}
mkdir "$out"
python3 "$d/fit.py" "$w" "$out/frozen" NE
python3 "$d/score.py" "$w" "$out/frozen" "$out/baseline"
python3 "$d/nested.py" "$w" "$out/follow"
python3 "$d/diagnostics.py" "$w" "$out/follow"
(cd "$out/frozen"; sha256sum -c -) < "$d/neural-baseline.sha256"
cmp "$out/frozen/freeze.sha256" "$d/neural-baseline.sha256"
for f in "$d"/baseline/* "$d"/follow/*; do
    cmp "$out/${f#"$d"/}" "$f"
done
echo 'All held-day predictions and results reproduced exactly.'
