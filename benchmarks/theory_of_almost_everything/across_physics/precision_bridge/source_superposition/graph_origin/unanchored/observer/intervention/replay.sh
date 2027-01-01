#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$tmp"/{san/hasa/urhasa,run}
cp "$root"/san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector,polynomial_codec}.py "$tmp/san/hasa/"
cp "$root"/san/hasa/urhasa/{__init__,writer,terms,abstract,discovery,experiment}.py "$tmp/san/hasa/urhasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$src"/../triples.tsv.gz "$tmp/"
cp "$src"/*.py "$src"/replay.sh "$tmp/run/"
cd "$tmp"
sha256sum -c "$src/INPUTS.sha256"
cd run
python particles.py
python design.py
cmp out/plan.json "$src/out/plan.json"
python score.py
python cost.py | tee out/cost.txt
python relax.py
python continuous.py | tee out/continuous.txt
python test_projection.py -v
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "All raw files and summaries reproduced byte for byte."
