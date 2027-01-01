#!/usr/bin/env bash
# From the repository root: nohup bash experiments/sc_hasa_duality/replay.sh </dev/null >replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
d=experiments/sc_hasa_duality
p=adversarial_self_abstractor/proofs
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/$p"
export LEAN_PATH="$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
lean_bin=${LEAN:-lean}
"$lean_bin" --version
python3 -c 'import sys,numpy;print("Python",sys.version.split()[0],"NumPy",numpy.__version__)'
files=(CompositionDuality CompositionLaws CompositionTrace)
for unit in "${files[@]}"; do
  "$lean_bin" -DwarningAsError=true -o "$tmp/$p/$unit.olean" "$p/$unit.lean"
  echo "import adversarial_self_abstractor.proofs.$unit" >> "$tmp/Audit.lean"
done
for unit in "${files[@]}"; do
  awk '/^theorem / {print "#print axioms SAN.CompositionDuality." $2}' "$p/$unit.lean" >> "$tmp/Audit.lean"
done
"$lean_bin" -DwarningAsError=true "$tmp/Audit.lean" | tee "$tmp/axioms"
python3 - "$tmp/axioms" <<'PY'
import pathlib, re, sys
audit = pathlib.Path(sys.argv[1]).read_text().splitlines()
# The private count_codes helper is checked transitively via trace_lower.
if len(audit) != 38:
    raise RuntimeError(f"Unexpected theorem count {len(audit)}")
for row in audit:
    if row.endswith("does not depend on any axioms"):
        continue
    m = re.search(r"depends on axioms: \[(.*)\]$", row)
    if not m or set(m[1].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}:
        raise RuntimeError(row)
print(f"Verified {len(audit)} public theorems. No unexpected axioms.")
PY
python3 "$d/loops.py" > "$tmp/run1"
python3 "$d/loops.py" > "$tmp/run2"
cmp "$tmp/run1" "$tmp/run2"
cmp "$tmp/run1" "$d/results.json"
echo "Both runs match the reference byte for byte."
sha256sum "$p"/Composition{Duality,Laws,Trace}.lean "$d"/{loops.py,replay.sh,results.json}
