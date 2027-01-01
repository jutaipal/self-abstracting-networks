#!/usr/bin/env bash
# Run with nohup bash replay.sh from this folder. No checkout files are changed.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
old=$(cd "$src/.." && pwd)
root=$(cd "$src/../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$tmp"
mkdir -p "$tmp"/{san/hasa,language,out}
cp "$root"/san/hasa/{contradiction,math_graph_projector,frame_consolidator,finitist_graph_mdl,revision}.py "$tmp/san/hasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$old"/*.py "$tmp/"
cp "$old"/out/{designs.json,endpoints.tsv.gz,stress.tsv,panels.tsv} "$tmp/out/"
cp "$src"/*.py "$src/replay.sh" "$tmp/language/"
(cd "$old" && sha256sum -c OUTPUTS.sha256)
cd "$tmp"
sha256sum -c "$old/INPUTS.sha256"
sha256sum -c "$src/INPUTS.sha256"
python test_stage.py -v
cd language
python test_revision.py -v
python measure.py
python evaluate.py
python followup.py
python counterexample.py
python audit.py | tee out/audit.txt
sha256sum --check "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "Revision outputs reproduced byte for byte."
