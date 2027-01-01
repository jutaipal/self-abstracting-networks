#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../../../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$tmp"/{san/hasa/urhasa,run}
cp "$root"/san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector,polynomial_codec}.py "$tmp/san/hasa/"
cp "$root"/san/hasa/urhasa/{__init__,writer,terms,abstract,discovery,empirical}.py "$tmp/san/hasa/urhasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$src"/*.py "$src"/replay.sh "$tmp/run/"
cd "$tmp"
sha256sum -c "$src/INPUTS.sha256"
cd run
python simulate.py develop
python freeze.py
cmp out/models.json.gz "$src/out/models.json.gz"
python simulate.py test
python verify.py
python wire.py
python test_noisy.py -v
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "Complete isolated replay matches every recorded output."
