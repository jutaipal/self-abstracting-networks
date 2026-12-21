#!/usr/bin/env bash
# Start via nohup (see README). Child processes inherit ignored SIGHUP.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 ]]; then echo 'Usage: run_gpu.sh OUT [train.py arguments...]' >&2; exit 2; fi
out="$1"; shift
parent="$(realpath ../motifteach_pilot)"
if [[ ! -f "$parent/scaled.npz" || ! -f "$parent/confirm.npz" || ! -f "$parent/motifteach/teach.py" || ! -f "$parent/score_assay.py" || ! -d "$parent/test_subset_ids" || ! -d "$parent/public_leaderboard_ids" ]]; then
    echo "Preparing pinned DREAM data in $parent (first run only)"
    ( cd "$parent"; bash fetch_inputs.sh )
fi
python -u train.py --parent "$parent" --out "$out" --device cuda "$@"
python -u score.py --run "$out" --device cuda --orth-readout
python -u package_results.py --run "$out"
