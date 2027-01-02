#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
unset PYTHONOPTIMIZE
(cd ../density && lean -DwarningAsError=true -o "$tmp/Density.olean" Density.lean > "$tmp/dependency")
cmp ../density/proof.log "$tmp/dependency"
lean -DwarningAsError=true Dynamics.lean > "$tmp/proof.log"
cmp proof.log "$tmp/proof.log"
if grep -E 'sorryAx|native_decide|^axiom ' Dynamics.lean "$tmp/proof.log"; then exit 1; fi
python3 -B sweep.py "$tmp/orbits.csv"
cmp orbits.csv "$tmp/orbits.csv"
printf '%s\n' 'Lean and all temporal and spatial checks reproduced.'
