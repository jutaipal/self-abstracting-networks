#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../../.." && pwd)
test -f "$root/san/hasa/contradiction.py"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/san/hasa"
cp "$root"/san/hasa/{contradiction,math_graph_projector,frame_consolidator,finitist_graph_mdl}.py "$tmp/san/hasa/"
touch "$tmp/san/__init__.py" "$tmp/san/hasa/__init__.py"
export PYTHONPATH="$tmp"
cp "$src"/*.py "$tmp/"
cd "$tmp"
sha256sum --check "$src/INPUTS.sha256"
python test_stage.py -v
python pilot.py
python check.py | tee out/check.txt
python stress.py
sha256sum --check "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "All stored outputs reproduced."
