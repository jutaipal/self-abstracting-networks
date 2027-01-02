#!/bin/sh
set -eu
cd "$(dirname "$0")"
here=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
(cd ../../carriers && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/dep")
(cd ../dimension && for m in Capacity Lattice Motion; do
  lean -DwarningAsError=true -o "$tmp/$m.olean" "$m.lean"
done > "$tmp/dimension")
cmp "$here/../dimension/proof.log" "$tmp/dimension"
for m in Balance Records; do
  lean -DwarningAsError=true -o "$tmp/$m.olean" "$m.lean"
done > "$tmp/proof"
if grep -E 'sorryAx|native_decide|^axiom ' "$tmp/proof" *.lean; then exit 1; fi
cmp proof.log "$tmp/proof"
python3 check.py "$tmp/results.json"
cmp results.json "$tmp/results.json"
printf '%s\n' 'Rebuilt dependencies, checked all proofs and replayed every price and control.'
