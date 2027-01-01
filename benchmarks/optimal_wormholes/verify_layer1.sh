#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_SC_ROOT:?point to SAN 41801dd5bbe041eac103088316e57b7ab75698a1}"
export PYTHONPATH="$SAN_SC_ROOT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
here=$PWD
(cd "$SAN_SC_ROOT" && nohup sha256sum -c "$here"/{wave_sc,layer1}.sha256)
out=${1:-layer1_run}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for dest in "$out" "$tmp"; do
  nohup python3 layer1_trial.py "$dest"
  nohup python3 check_layer1.py "$dest" > "$dest/check.txt"
done
for path in "$tmp"/*; do
  case "$path" in *_timing.tsv|*/costs.tsv) continue;; esac
  cmp "$path" "$out/$(basename "$path")"
done
cat "$out/check.txt"
