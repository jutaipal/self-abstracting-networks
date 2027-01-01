#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="$tmp/bridge/source/run"
export PYTHONPATH="$tmp:$base"
mkdir -p "$tmp"/{san/hasa/urhasa,bridge/out,bridge/source/out} "$base"/{out,unanchored/out}
cp "$root"/san/hasa/{frame_consolidator,finitist_graph_mdl,math_graph_projector,polynomial_codec}.py "$tmp/san/hasa/"
cp "$root"/san/hasa/urhasa/{__init__,writer,terms,abstract,discovery,experiment}.py "$tmp/san/hasa/urhasa/"
touch "$tmp"/san/{,hasa/}__init__.py
cp "$src"/../out/{invariants.json,without_phase.tsv} "$base/out/"
cp "$src"/../{decoder,codecs_physics,terrain}.py "$base/"
cp "$src"/*.py "$src"/replay.sh "$base/unanchored/"
cd "$tmp"
# No access to the calibration table or historical targets until after fitting.
sha256sum -c "$src/INPUTS.sha256"
cd "$base/unanchored"
python prepare.py
cmp candidates.tsv "$src/candidates.tsv"
python select_batch.py
cmp out/design.json "$src/out/design.json"
python simulate.py
python certify.py
python meta.py
python dialects.py
python context_null.py
python transfer_context.py
cp "$src"/../../../out/signals.tsv.gz "$tmp/bridge/out/"
cp "$src"/../../out/calibration.tsv.gz "$tmp/bridge/source/out/"
sha256sum -c "$src/AUDIT_INPUTS.sha256"
python audit.py | tee out/audit.txt
python test_experiment.py -v
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "Isolated replay reproduced all outputs byte for byte."
