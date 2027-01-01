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
cp "$out"/*.json "$out"/*_test.tsv "$out"/*_choices.tsv "$tmp/"
for dest in "$out" "$tmp"; do
  nohup python3 check_fast.py "$dest" > "$dest/fast.txt"
  nohup python3 layer1_confirm.py "$dest" > "$dest/fresh_check.txt"
  nohup python3 layer1_original.py "$dest" wave_results > "$dest/original_check.txt"
done
for n in permutations.tsv original.tsv original_check.txt fresh.tsv fresh_test.tsv fresh_check.txt; do
  cmp "$out/$n" "$tmp/$n"
done
cat "$out"/{fast,fresh_check,original_check}.txt
