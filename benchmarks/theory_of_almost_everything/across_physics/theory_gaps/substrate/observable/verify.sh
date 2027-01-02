#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
lean --version
(cd ../../carriers && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean)
lean -DwarningAsError=true Observable.lean >"$tmp/proof.log"
lean -DwarningAsError=true Phases.lean >"$tmp/phases.log"
for log in proof.log phases.log; do
    cmp "$log" "$tmp/$log"
    if grep -q sorryAx "$log"; then exit 1; fi
done
python3 enumerate.py >"$tmp/enumeration.json"
cmp enumeration.json "$tmp/enumeration.json"
echo "Both proofs, axiom reports and the exhaustive enumeration reproduced."
if [ "$#" -gt 0 ]; then
    test "$#" -eq 2
    python3 projector_check.py "$1" "$2" >"$tmp/projector.json"
    cmp projector.json "$tmp/projector.json"
    echo "The recursive projector and both controls reproduced."
fi
