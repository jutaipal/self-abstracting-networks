#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../../../../../.. && pwd)
export PYTHONPATH="$PWD/..:$root" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lean Residual.lean > "$tmp/proof.txt"
diff -u verified.txt "$tmp/proof.txt"
if grep -E 'sorryAx|Classical.choice|warning:|error:' "$tmp/proof.txt"; then exit 1; fi
for pass in 1 2; do
    fold="$tmp/$pass"
    python mask.py ../data "$fold/panels"
    cp locate.py ../prepare.py ../discover.py "$fold/"
    (cd "$fold"; PYTHONPATH="$root" python locate.py panels out)
    diff -q out/decisions.csv "$fold/out/decisions.csv"
    python audit.py ../data "$fold/out"
    python gaps.py ../data "$fold/out"
    diff -rq out "$fold/out"
    if [[ "$pass" == 1 ]]; then python checks.py "$fold/panels" "$fold/out"; fi
done
echo 'Lean verification and two byte-identical replays passed.'
