#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cp CompressionSearch.lean SearchBarrier.lean CertifiedSearch.lean Conditional.lean Trace.lean Demo.lean Audit.lean "$build/"
nohup lean --version
nohup python3 --version
sha256sum results.csv
cd "$build"
export LEAN_PATH="$build"
for mod in CompressionSearch SearchBarrier CertifiedSearch Conditional Trace Demo; do
    nohup lean -DwarningAsError=true -o "$mod.olean" "$mod.lean"
    echo "Verified $mod.lean"
done
nohup lean -DwarningAsError=true Audit.lean > axioms.txt
cat axioms.txt
nohup python3 - <<'PY'
from pathlib import Path
import re

allowed = {"propext", "Classical.choice", "Quot.sound"}
reports = Path("axioms.txt").read_text().splitlines()
if len(reports) != 26:
    raise SystemExit("Incomplete axiom inventory")
for line in reports:
    match = re.fullmatch(r"'.+' depends on axioms: \[(.*)\]", line)
    if not match or set(match[1].split(", ")) - allowed:
        raise SystemExit("Unexpected axiom report: " + line)
PY
nohup lean --run Demo.lean > run1.csv
nohup lean --run Demo.lean > run2.csv
cmp run1.csv run2.csv
cmp run1.csv "$root/results.csv"
echo "Two runs match the committed CSV byte for byte."
nohup python3 "$root/audit.py" run1.csv
