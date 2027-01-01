#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../../.. && pwd)" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/blind"
cp data/*_inputs.csv data/*_train.csv "$tmp/blind/"
for pass in one two; do
    dest="$tmp/$pass"
    python fit.py "$tmp/blind" "$dest"
    python checks.py forecast "$tmp/blind" "$dest"
    python ablate.py "$tmp/blind" "$dest"
    for file in neutrons dwarfs translation clocks alternatives ablations; do
        diff -q "out/$file.json" "$dest/$file.json"
    done
    python score.py data "$dest"
    python checks.py score data "$dest"
    # Inversion re-uses measured heights as INPUT only after forecast scoring.
    python inverse.py data "$dest"
    diff -rq out "$dest"
done
diff -rq "$tmp/one" "$tmp/two"
echo 'Both passes reproduced all archived numerical records.'
