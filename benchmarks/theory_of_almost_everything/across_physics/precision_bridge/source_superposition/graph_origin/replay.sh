#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$tmp"
mkdir -p "$tmp"/{san/hasa/urhasa,bridge/out,bridge/source/out,bridge/source/run}
cp "$root"/san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector,polynomial_codec}.py "$tmp/san/hasa/"
cp "$root"/san/hasa/urhasa/{__init__,writer,terms,abstract,discovery}.py "$tmp/san/hasa/urhasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$src"/../../out/signals.tsv.gz "$tmp/bridge/out/"
cp "$src"/../out/calibration.tsv.gz "$tmp/bridge/source/out/"
cp "$src"/*.py "$src"/replay.sh "$tmp/bridge/source/run/"
cd "$tmp"
sha256sum -c "$src/INPUTS.sha256"
cd bridge/source/run
python test_graph.py -v
python invariants.py
python discover.py
python transfer.py
python codecs_physics.py
python ablate.py
python audit.py | tee out/audit.txt
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "Graph-first outputs reproduced byte for byte."
