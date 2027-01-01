#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
LEAN=${LEAN:-lean}
"$LEAN" --version
"$LEAN" -DwarningAsError=true --root=../attribution -o "$tmp/Attribution.olean" ../attribution/Attribution.lean
for name in Capacity Clock Minimum Occam Native
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$name.olean" "$name.lean"
done
python3 -B -c 'import sys, numpy as np; print(sys.version.split()[0], np.__version__)'
python3 -B evaluate.py "$tmp/out"
python3 -B uncalibrated.py "$tmp/out"
diff -r out "$tmp/out"
echo "Full deterministic replay matched."
