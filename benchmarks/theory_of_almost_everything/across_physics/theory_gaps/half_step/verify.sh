#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
cd "$root"
sha256sum -c "$here/../finite_composition/INPUTS.sha256"
cd "$here"
sha256sum -c INPUTS.sha256

sources() {
    folder=$1
    sha=$2
    list=$3
    if [ ! -d "$folder" ]; then
        mkdir -p "$folder"
        while read -r digest file; do
            git -C "$root" show "$sha:adversarial_self_abstractor/proofs/$file" > "$folder/$file"
        done < "$here/$list"
    fi
    (cd "$folder" && sha256sum -c "$here/$list")
}
old=${ORIGINALS:-$tmp/old}
new=${UPDATE:-$tmp/new}
sources "$old" 0417199e1c01caa12c500c3db7b05aaaf9f55ef1 ORIGINALS.sha256
sources "$new" 09895c4560dd6ed95f4b707e79d8f57f4756c019 UPDATE.sha256
if [ -z "${RADIATION:-}" ]; then
    RADIATION="$tmp/radiation"
    mkdir -p "$RADIATION"
    for name in Radon Pechblende; do
        curl -fsSL "https://raw.githubusercontent.com/PhyPiDAQ/EducatorsGuide/53b9c2879882c1a3691a3489171602e946b04733/experiments/data/$name.csv" -o "$RADIATION/$name.csv"
    done
fi
export RADIATION
(cd "$RADIATION" && sha256sum -c "$here/Radiation.sha256")
check() {
    src=$1
    "$LEAN" -DwarningAsError=true -o "$tmp/$src.olean" "$src.lean" > "$tmp/$src.log" 2>&1 || {
        cat "$tmp/$src.log"
        exit 1
    }
    cat "$tmp/$src.log"
    if grep -Eq 'sorryAx|native_decide|^axiom ' "$tmp/$src.log" "$src.lean"
    then exit 1
    fi
}
"$LEAN" --version
(cd "$old" && check StepwiseTimeEvolutionTheory && check InformationWindConservationTheory && check CompositionalPhysicsClosureTheory)
(cd "$new" && check CompositionalPhysicsClosureTheory)
(cd ../carriers && check Information)
for s in Simulation Memory Checks Rarity
do
    check "$s"
    test "$(grep -c '^theorem ' "$s.lean")" = "$(grep -c '^#print axioms ' "$s.lean")"
done
cd "$tmp"
export PYTHONPATH="$new:$root${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -c 'import numpy,sys; print(sys.version.split()[0],numpy.__version__)'
python3 -B "$here/design.py"
cmp design.json "$here/design.json"
python3 -B "$here/audit.py"
python3 -B "$old/compositional_physics_observables.py" > out/gemini.json
python3 -B "$new/compositional_physics_observables.py" > out/gemini2.json
python3 -B "$here/streams.py"
python3 -B "$here/sensitivity.py"
diff -r "$here/out" "$tmp/out"
echo 'Designs, calculator outputs, observations, null controls and packets matched byte for byte.'
