#!/bin/sh
# Deterministic audit of the archived measurements. With --live also
# repeat the benchmark and compare assignments, operation and data checksums.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
python3 -c 'import sys,numpy;print(sys.version.split()[0],numpy.__version__)'
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
cd "$here"
sha256sum -c INPUTS.sha256
"$LEAN" -DwarningAsError=true -o "$tmp/Interface.olean" Interface.lean > "$tmp/proof.log"
"$LEAN" -DwarningAsError=true Scale.lean > "$tmp/scale.log"
cmp proof.log "$tmp/proof.log"
cmp scale.log "$tmp/scale.log"
awk '/^theorem / {print $2}' Interface.lean Scale.lean > "$tmp/expected"
cut -d"'" -f2 proof.log scale.log | cut -d. -f2 > "$tmp/actual"
cmp "$tmp/expected" "$tmp/actual"
test "$(wc -l < "$tmp/actual")" -eq 14
if grep -En 'sorryAx|native_decide|^axiom |\bsorry\b' proof.log scale.log Interface.lean Scale.lean
then
    exit 1
fi
cd "$tmp"
python3 "$here/design.py"
python3 "$here/score.py"
python3 "$here/scale.py"
python3 "$here/repeat.py"
diff -r results "$here/results"
echo "14 theorems, simulations and all archived analyses verified."
if [ "${1:-}" = "--live" ]; then
    sh "$here/measure.sh" repeats
    for s in 852103 852149
    do
        repeats/timing "$s" 20 > "repeats/$s.csv"
    done
    for s in 852013 852041 852103 852149
    do
        cut -d, -f1-9,11-13 "repeats/$s.csv" > fresh
        cut -d, -f1-9,11-13 "$here/observed/$s.csv" > orig
        cmp orig fresh
    done
    echo "All 2560 live cells matched on every field except elapsed time (excluded)."
    if [ -n "${REPLAY_OUT:-}" ]; then
        mkdir "$REPLAY_OUT"
        cp repeats/*.csv "$REPLAY_OUT/"
    fi
fi
