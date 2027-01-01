#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lean="${LEAN:-lean}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out"
"$lean" --version
for file in Uncertain NoisePlan Repeat; do
  "$lean" -DwarningAsError=true -o "$out/$file.olean" "$file.lean"
  echo "$file.lean passed"
done
# Check every named public result, including its transitive dependencies.
echo 'import Repeat' > "$out/Audit.lean"
awk '$1 == "theorem" { print "#print axioms UrHASA.Uncertain."$2 }' \
    Uncertain.lean NoisePlan.lean >> "$out/Audit.lean"
awk '$1 == "theorem" { print "#print axioms UrHASA.Uncertain.Repeat."$2 }' \
    Repeat.lean >> "$out/Audit.lean"
"$lean" -DwarningAsError=true "$out/Audit.lean" | tee "$out/axioms"
python3 - "$out/Audit.lean" "$out/axioms" <<'PY'
import re, sys
from pathlib import Path
wanted = set(re.findall(r"#print axioms (\S+)", Path(sys.argv[1]).read_text()))
result = Path(sys.argv[2]).read_text()
seen = set(re.findall(r"'(UrHASA\.[^']+)'", result))
if not wanted or wanted != seen:
    raise SystemExit("incomplete theorem audit: " + repr(wanted ^ seen))
permitted = {"propext", "Classical.choice", "Quot.sound"}
for names in re.findall(r"depends on axioms: \[([^\]]*)\]", result):
    unexpected = set(map(str.strip, names.split(","))) - permitted
    if unexpected:
        raise SystemExit("unexpected axioms: " + repr(unexpected))
print(f"Audited {len(wanted)} public results")
PY
sha256sum Uncertain.lean NoisePlan.lean Repeat.lean
