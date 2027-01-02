#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" LEAN_PATH="$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
cd "$root"
sha256sum -c "$here/../INPUTS.sha256"
cd "$here"
"$LEAN" --version
for src in Criterion Gates Witness Readout Optimal Boundary Missing
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$src.olean" "$src.lean" > "$tmp/$src.log" 2>&1 || { cat "$tmp/$src.log"; exit 1; }
    cat "$tmp/$src.log"
    test "$(grep -c '^theorem ' "$src.lean")" = "$(grep -c '^#print axioms ' "$src.lean")"
    if grep -Eq 'sorryAx|native_decide|^axiom ' "$tmp/$src.log" "$src.lean"
    then exit 1
    fi
done
cd "$tmp"
python3 -B -c 'import numpy,sys; print(sys.version.split()[0],numpy.__version__)'
python3 -B "$here/catalogue.py"
cmp programs.json "$here/programs.json"
cmp Witness.lean "$here/Witness.lean"
python3 -B "$here/check_code.py"
python3 -B "$here/audit.py"
diff -r "$here/out" "$tmp/out"
echo 'Catalogue, proof witnesses and all numeric outputs matched byte for byte.'
