#!/bin/sh
set -eu
cd "$(dirname "$0")"
here=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
(cd ../../carriers && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/dependency")
for module in Capacity Lattice Motion; do
  lean -DwarningAsError=true -o "$tmp/$module.olean" "$module.lean"
done > "$tmp/log"
if grep -E 'sorryAx|native_decide|^axiom ' "$tmp/log" *.lean; then exit 1; fi
cmp "$here/proof.log" "$tmp/log"
python3 check.py "$tmp/blocks.csv"
cmp "$here/blocks.csv" "$tmp/blocks.csv"
printf '%s\n' 'Verified axiom reports and all enumerated cells.'
