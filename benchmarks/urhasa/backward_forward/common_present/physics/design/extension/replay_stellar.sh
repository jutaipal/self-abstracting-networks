#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../../../../../.. && pwd)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root:$PWD/..:$PWD/../.."
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
mkdir "$temp/data" "$temp/out"
if (( $# )); then
    python gaia.py "$1" "$2" "$temp/rebuilt"
    for f in gaia.csv training.csv targets.csv; do cmp "data/$f" "$temp/rebuilt/$f"; done
fi
cp data/{gaia,training}.csv "$temp/data"
cp stellar.py ../design.py ../../compose.py ../../out/dwarfs.json "$temp"
(cd "$temp" && PYTHONPATH="$root" python stellar.py data dwarfs.json out/stellar_forecasts.json)
cmp out/stellar_forecasts.json "$temp/out/stellar_forecasts.json"
python stellar_score.py data "$temp/out"
cmp out/stellar.csv "$temp/out/stellar.csv"
cmp out/stellar_scores.json "$temp/out/stellar_scores.json"
echo 'Matched stellar forecasts, per-object scores and shuffled controls.'
