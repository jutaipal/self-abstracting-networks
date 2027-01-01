#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
g=benchmarks/urhasa/sc_hasa/grounding
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
# Use the source files directly in a clean namespace to avoid unrelated
# optional dependencies in the research package's top-level imports.
modules=(san/hasa/urhasa/{__init__,interventions,terms,writer,abstract}.py
         san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector,polynomial_codec}.py
         san/visionary/semantic_composer.py)
export PYTHONPATH="$tmp/src"
for f in "${modules[@]}"; do
    mkdir -p "$PYTHONPATH/$(dirname "$f")"
    cp "$f" "$PYTHONPATH/$f"
done
touch "$PYTHONPATH/san/__init__.py"
lean_bin=${LEAN:-lean}
"$lean_bin" --version
python3 -c 'import sys,numpy;print("Python",sys.version.split()[0],"NumPy",numpy.__version__)'
for unit in Grounding Effects; do
    cat "$g/$unit.lean" > "$tmp/$unit.lean"
    awk -v unit="$unit" '/^theorem /{print "#print axioms UrHASA." unit "." $2}' "$g/$unit.lean" >> "$tmp/$unit.lean"
    "$lean_bin" -DwarningAsError=true "$tmp/$unit.lean" | tee -a "$tmp/proof"
done
python3 - "$tmp/proof" <<'PY'
import pathlib,re,sys
proof=pathlib.Path(sys.argv[1]).read_text().splitlines()
if len(proof)!=10:
    raise ValueError(proof)
for s in proof:
    if not s.endswith("does not depend on any axioms"):
        m=re.search(r"depends on axioms: \[(.*)\]$",s)
        if not m or set(m[1].split(", "))-{"propext","Quot.sound","Classical.choice"}:
            raise ValueError(s)
PY
python3 "$g/freeze.py" "$tmp/frozen.json" > "$tmp/fit.log"
cmp "$g/frozen.json" "$tmp/frozen.json"
python3 "$g/blind_test.py" "$tmp/frozen.json" "$tmp/results"
for f in "$g"/results/*.jsonl; do cmp "$f" "$tmp/results/${f##*/}"; done
python3 "$g/satisfiable.py" "$tmp/frozen.json" "$tmp/independent.jsonl"
python3 "$g/design.py" "$tmp/frozen.json" "$tmp/designs.json"
cmp "$g/designs.json" "$tmp/designs.json"
python3 "$g/transfer.py" "$tmp/designs.json" "$tmp/transfer.json"
python3 "$g/execute.py" "$tmp/effects.json"
cmp "$g/effects.json" "$tmp/effects.json"
python3 "$g/effect_test.py" "$tmp/effects.json" "$tmp/executed.jsonl"
python3 "$g/summarize.py" "$tmp" > "$tmp/summary.json"
for f in independent.jsonl transfer.json executed.jsonl summary.json; do cmp "$g/$f" "$tmp/$f"; done
echo 'All frozen fits, raw tests and summaries reproduced byte for byte.'
sha256sum "$g"/*.py "$g"/*.json "$g"/*.jsonl "$g"/results/*.jsonl "$g"/{replay.sh,Grounding.lean,Effects.lean} "${modules[@]}"
