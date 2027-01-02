#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
unset PYTHONOPTIMIZE
lean -DwarningAsError=true Density.lean > "$tmp/proof.log"
cmp proof.log "$tmp/proof.log"
if grep -E 'sorryAx|native_decide|^axiom ' Density.lean "$tmp/proof.log"; then exit 1; fi
python3 -B costs.py "$tmp/expected.csv"
cmp expected.csv "$tmp/expected.csv"
printf '%s\n' 'All Lean and exact distribution checks reproduced.'
