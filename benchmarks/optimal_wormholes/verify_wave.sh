#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_SC_ROOT:?set absolute path to SAN tree at 41801dd5bbe041eac103088316e57b7ab75698a1}"
export PYTHONPATH="$SAN_SC_ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=${1:-wave_replay}
exe=${2:-reuse_build/reuse}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
manifest=$PWD/wave_sc.sha256
(cd "$SAN_SC_ROOT" && nohup sha256sum -c "$manifest")
for t in "$out" "$tmp"; do
  nohup python3 wave0.py "$t" > "$t/calibration_time.txt" 2>&1 || { cat "$t/calibration_time.txt"; exit 1; }
  nohup "$exe" wave "$t/blocks.tsv" > "$t/decisions.tsv"
  nohup python3 check_wave0.py "$t" > "$t/verification.txt"
done
for name in manifest.tsv calibration.json calibration.tsv blocks.tsv decisions.tsv block_scores.tsv verification.txt; do
  cmp "$out/$name" "$tmp/$name"
done
cat "$out/verification.txt"
