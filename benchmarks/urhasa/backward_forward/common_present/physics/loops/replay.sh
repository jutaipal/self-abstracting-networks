#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../../../.. && pwd)" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lean Closure.lean > "$tmp/proof.txt"
diff -u verification.txt "$tmp/proof.txt"
if grep -E 'sorryAx|Classical.choice|warning:|error:' "$tmp/proof.txt"; then exit 1; fi
for pass in 1 2; do
    folder="$tmp/$pass"
    python prepare.py data "$folder/blind"
    diff -rq blind "$folder/blind"
    cp discover.py prepare.py "$folder/"
    (cd "$folder"; python discover.py blind out)
    diff -q out/forecasts.json "$folder/out/forecasts.json"
    python score.py data ../data "$folder/out"
    diff -rq out "$folder/out"
done
echo 'Verified proof report and two numerical replays.'
