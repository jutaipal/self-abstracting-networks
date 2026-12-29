#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ref=$PWD
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cp Cutoff.lean Spring.lean Gates.lean Audit.lean lean-toolchain *.py "$build/"
cd "$build"
export LEAN_PATH="$build" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup lean --version
nohup python3 -c 'import platform,numpy; print(platform.machine(),platform.python_version(),numpy.__version__)'
for unit in Cutoff Spring Gates; do
    nohup lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
done
nohup lean -DwarningAsError=true Audit.lean > axioms.txt
cat axioms.txt
nohup python3 - <<'PY'
import re
from pathlib import Path
lines=Path("axioms.txt").read_text().splitlines()
if len(lines)!=14:
    raise SystemExit("incomplete proof inventory")
for line in lines:
    m=re.fullmatch(r"'.+' depends on axioms: \[(.+)\]",line)
    if not m or set(m[1].split(', '))-{'propext','Classical.choice','Quot.sound'}:
        raise SystemExit("Unexpected axiom report "+line)
PY
for task in exact barrier trial report followup spring audit; do
    nohup python3 "$task.py"
done
for csv in "$ref"/*.csv; do
    cmp "$csv" "$(basename "$csv")"
done
sha256sum *.csv
echo "All generated tables match the reference files byte for byte."
