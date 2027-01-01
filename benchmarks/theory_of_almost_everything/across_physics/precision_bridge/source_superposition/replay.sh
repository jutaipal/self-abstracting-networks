#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$tmp"
mkdir -p "$tmp"/{san/hasa,expansion,bridge/out,bridge/run}
cp "$root"/san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector}.py "$tmp/san/hasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$src"/../../expansion/studies.tsv "$tmp/expansion/"
cp "$src"/../out/signals.tsv.gz "$tmp/bridge/out/"
cp "$src"/*.py "$src"/{replay.sh,measured.tsv} "$tmp/bridge/run/"
cd "$tmp"
sha256sum -c "$src/INPUTS.sha256"
cd bridge/run
python tables.py
python learn.py
python matter.py
python design.py
python diagnostic.py
python simulate.py
python channel.py
python verify.py | tee out/verification.txt
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "All outputs reproduced byte for byte."
