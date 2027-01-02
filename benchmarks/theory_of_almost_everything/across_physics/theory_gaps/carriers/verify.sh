#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" LEAN_PATH="$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
cd "$root"
sha256sum -c "$here/../finite_composition/INPUTS.sha256"
cd "$here"
sha256sum -c INPUTS.sha256
"$LEAN" --version
check_proof() {
    src=$1
    "$LEAN" -DwarningAsError=true -o "$tmp/$src.olean" "$src.lean" > "$tmp/$src.log" 2>&1 || {
        cat "$tmp/$src.log"
        exit 1
    }
    cat "$tmp/$src.log"
    test "$(grep -c '^theorem ' "$src.lean")" = "$(grep -c '^#print axioms ' "$src.lean")"
    if grep -Eq 'sorryAx|native_decide|^axiom ' "$tmp/$src.log" "$src.lean"
    then exit 1
    fi
}
(cd ../attribution && check_proof Attribution)
(cd ../finite_composition/optimal && check_proof Criterion)
for s in Information Resources Observer Minimum Binary
do
    check_proof "$s"
done
cd "$tmp"
python3 -B -c 'import numpy,sys; print(sys.version.split()[0],numpy.__version__)'
python3 -B "$here/planner.py"
diff -r "$here/design" "$tmp/design"
python3 -B "$here/audit.py"
python3 -B "$here/binary.py"
python3 -B "$here/controls.py"
diff -r "$here/out" "$tmp/out"
echo 'Designs, observations, cost archive, challenge and decisions matched byte for byte.'
