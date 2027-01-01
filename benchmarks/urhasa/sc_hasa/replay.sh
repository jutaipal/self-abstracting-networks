#!/usr/bin/env bash
# From repo root run nohup bash benchmarks/urhasa/sc_hasa/replay.sh </dev/null > audit.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=benchmarks/urhasa/sc_hasa
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
lean_bin=${LEAN:-lean}
"$lean_bin" --version
python3 -c 'import sys,numpy;print("Python",sys.version.split()[0],"NumPy",numpy.__version__)'
cat "$d/SCConflictWidth.lean" > "$tmp/Audit.lean"
awk '/^theorem /{print "#print axioms SAN.SCConflictWidth." $2}' "$d/SCConflictWidth.lean" >> "$tmp/Audit.lean"
"$lean_bin" -DwarningAsError=true "$tmp/Audit.lean" | tee "$tmp/proof"
python3 - "$tmp/proof" <<'PY'
import pathlib,re,sys
proof=pathlib.Path(sys.argv[1]).read_text().splitlines()
if len(proof)!=6:
    raise ValueError(proof)
for s in proof:
    if not s.endswith("does not depend on any axioms"):
        m=re.search(r"depends on axioms: \[(.*)\]$",s)
        if not m or set(m[1].split(", "))-{"propext","Quot.sound","Classical.choice"}:
            raise ValueError(s)
PY
# Run the full experiment again and compare with the separately committed first runs.
python3 "$d/fit.py" "$tmp/frozen" > "$tmp/fit.log"
for f in "$d"/frozen/*.json; do cmp "$f" "$tmp/frozen/${f##*/}"; done
python3 "$d/check.py" "$tmp/frozen" "$tmp/results"
python3 "$d/boundary.py" "$tmp/frozen" "$tmp/results"
for f in "$d"/results/*.json; do cmp "$f" "$tmp/results/${f##*/}"; done
python3 "$d/summarize.py" "$tmp" > "$tmp/summary.json"
cmp "$d/summary.json" "$tmp/summary.json"
echo "Independent replay matches the original fits, raw results and summary byte for byte."
sha256sum "$d"/*.py "$d"/SCConflictWidth.lean "$d"/replay.sh "$d"/{frozen,results}/*.json "$d"/summary.json
sha256sum san/hasa/urhasa/{__init__,writer,terms,abstract}.py san/hasa/{frame_consolidator,red_plenty,polynomial_codec,math_graph_projector,finitist_graph_mdl}.py san/visionary/semantic_composer.py
