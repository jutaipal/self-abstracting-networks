#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../../../../.. && pwd)
export PYTHONPATH="$PWD/..:$root" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean -o "$tmp/Discrimination.olean" Discrimination.lean > "$tmp/axioms.txt"
lean -o "$tmp/Panel.olean" Panel.lean > "$tmp/panel_proof.txt"
lean Calibration.lean > "$tmp/calibration_proof.txt"
for file in axioms.txt panel_proof.txt calibration_proof.txt; do
    diff -u "$file" "$tmp/$file"
    if grep -E 'sorryAx|Classical.choice|warning:|error:' "$tmp/$file"; then exit 1; fi
done
for pass in 1 2; do
    work="$tmp/$pass"
    python hide.py ../data data "$work/blind"
    diff -rq blind "$work/blind"
    cp ../compose.py design.py "$work/"
    (cd "$work"; PYTHONPATH="$root" python design.py blind out)
    for f in forecast writer; do diff -q "out/$f.json" "$work/out/$f.json"; done
    python reveal.py ../data data "$work/out"
    python propose.py "$work/blind" "$work/out"
    python historical.py ../data "$work/out"
    python stress.py "$work/out"
    python certificate.py "$work/out" > "$work/Panel.lean"
    diff -u Panel.lean "$work/Panel.lean"
    diff -rq out "$work/out"
done
echo 'Two numerical replays match the archive and three Lean files verified.'
