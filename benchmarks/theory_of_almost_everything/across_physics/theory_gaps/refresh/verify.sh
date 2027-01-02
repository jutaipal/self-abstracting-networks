#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
LEAN=${LEAN:-lean}
cd "$root"
sha256sum -c "$here/../finite_composition/INPUTS.sha256"
cd "$here"
sha256sum -c INPUTS.sha256
if [ -z "${ORIGINALS:-}" ]; then
    ORIGINALS=$tmp/src
    mkdir "$ORIGINALS"
    git -C "$root" show 0417199e1c01caa12c500c3db7b05aaaf9f55ef1:adversarial_self_abstractor/proofs/StepwiseTimeEvolutionTheory.lean > "$ORIGINALS/StepwiseTimeEvolutionTheory.lean"
fi
check() {
    src=$1
    "$LEAN" -DwarningAsError=true -o "$tmp/$src.olean" "$src.lean" > "$tmp/$src.log" 2>&1 || {
        cat "$tmp/$src.log"
        exit 1
    }
    cat "$tmp/$src.log"
    if grep -Eq 'sorryAx|native_decide|^axiom ' "$tmp/$src.log" "$src.lean"; then exit 1; fi
}
"$LEAN" --version
(cd "$ORIGINALS" && sha256sum -c "$here/SOURCE.sha256" && check StepwiseTimeEvolutionTheory)
(cd ../half_step && check Simulation)
(cd ../attribution && check Attribution)
for src in Readout Crossed Origin Design Innovation
do
    check "$src"
    test "$(grep -c '^theorem ' "$src.lean")" = "$(grep -c '^#print axioms ' "$src.lean")"
done
cd "$tmp"
python3 -B -c 'import numpy,sys; print(sys.version.split()[0],numpy.__version__)'
python3 -B "$here/design.py"
cmp "$here/design.json" design.json
python3 -B "$here/audit.py"
diff -r "$here/out" out
python3 -B "$here/rival.py"
cmp "$here/rival.json" rival.json
python3 -B "$here/confirm.py"
diff -r "$here/validation" validation
echo 'Both designs, arm counts, null controls, calls and summaries matched byte for byte.'
