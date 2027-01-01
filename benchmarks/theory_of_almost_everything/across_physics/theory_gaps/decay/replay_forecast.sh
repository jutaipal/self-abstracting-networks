#!/usr/bin/env bash
# Invoke with nohup bash replay_forecast.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD"
root=$(cd ../../../../.. && pwd)
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root:$src:$src/pinned"
export DATA="$src/radiation" LAB="$src/lab"
nohup python fetch.py
work=$(mktemp -d "$src/replay.XXXXXXXX")
echo "Outputs in $work"
cp director.json lab_hashes.json "$work/"
cd "$work"
for module in lab_data lab_forecast lab_sync lab_repeat lab_clock forecast_test crossing_test test_forecast_guard audit_crossing; do
    echo "$module"
    nohup python "$src/$module.py"
done
nohup lean -DwarningAsError=true "$src/Crossing.lean" > crossing.log
cat crossing.log
nohup sha256sum -c "$src/verified/NUMERIC_CHECKS"
