#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../../../../../.. && pwd)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
PYTHONPATH="$root:$PWD/..:$PWD/../.." python mask.py data "$temp/blind"
cmp blind/settings.json "$temp/blind/settings.json"
cp forecast.py ../design.py ../../compose.py "$temp"
(cd "$temp" && python forecast.py blind out)
cmp out/forecasts.json "$temp/out/forecasts.json"
PYTHONPATH="$root:$PWD/..:$PWD/../.." python score.py data "$temp/out"
for file in summary.json positions.csv phase_runs.csv; do
    cmp "out/$file" "$temp/out/$file"
done
echo 'Matched blinded settings, forecasts, scores and phase tables.'
