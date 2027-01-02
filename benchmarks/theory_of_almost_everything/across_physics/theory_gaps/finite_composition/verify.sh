#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
root=$(cd ../../../../.. && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
(cd "$root" && sha256sum -c "$here/INPUTS.sha256")
for file in Product Interface Lift Counterworld Sign Mixture Quantization
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$file.olean" "$file.lean"
done
if [ -n "${ORIGINALS:-}" ]; then
    (cd "$ORIGINALS" && sha256sum -c "$here/ORIGINALS.sha256")
    for file in AntiMonaLisaIndividualityAndWormholeTheory TwoAxiomTraversalMDLTheory CompositionalAtlasCapstoneTheory
    do
        "$LEAN" -DwarningAsError=true "$ORIGINALS/$file.lean"
    done
fi
(
    cd "$tmp"
    python3 -B -c 'import numpy as np,sys; print(sys.version.split()[0], np.__version__)'
    python3 -B "$here/design.py"
    python3 -B "$here/evaluate.py"
    python3 -B "$here/resolution.py"
)
diff -r "$here/out" "$tmp/out"
echo "Every output matched byte for byte."
