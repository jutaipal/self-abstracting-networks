#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
python3 -c 'import sys,numpy,scipy;print(sys.version.split()[0],numpy.__version__,scipy.__version__)'
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
(cd "$here/../sharing" && "$LEAN" -DwarningAsError=true -o "$tmp/Interface.olean" Interface.lean > "$tmp/dep.log")
cd "$here"
for src in World Minimum Controller Nesting
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$src.olean" "$src.lean" >> "$tmp/log"
done
if grep -E 'sorryAx|^axiom |native_decide|\bsorry\b' "$tmp/dep.log" "$tmp/log" World.lean Minimum.lean Controller.lean Nesting.lean
then
    exit 1
fi
test "$(grep -c '^.\w*\.' "$tmp/log")" -eq 23
cat "$tmp/log"
python3 design.py "$tmp/design.json"
python3 simulate.py "$tmp"
python3 marginal.py "$tmp"
for study in force controls wave visibility order
do
    python3 "$study.py" "$tmp/$study.json"
done
for file in world-872013.csv world-872041.csv design.json simulation.json marginal.json force.json controls.json wave.json visibility.json order.json
do
    cmp "$file" "$tmp/$file"
    echo "Reproduced $file"
done
if [ "$#" -gt 0 ]; then
    python3 independence.py "$1" "$tmp/independence.json"
    cmp independence.json "$tmp/independence.json"
    echo "Reproduced independence.json"
fi
