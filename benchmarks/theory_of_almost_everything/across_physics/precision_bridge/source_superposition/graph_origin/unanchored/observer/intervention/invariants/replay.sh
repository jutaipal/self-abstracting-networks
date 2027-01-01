#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$work"
cp "$src"/{generate,learn,audit}.py "$src"/replay.sh .
sha256sum -c "$src/INPUTS.sha256"
python generate.py
python learn.py
cmp out/basis.json.gz "$src/out/basis.json.gz"
python audit.py | tee out/audit.txt
sha256sum -c "$src/OUTPUTS.sha256"
diff -qr out "$src/out"
echo "All files reproduced byte for byte."
