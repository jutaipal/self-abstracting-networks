#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:-replay}"
cd "${1:-replay}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$here/check.py" > summary.txt
lean -DwarningAsError=true "$here/Relations.lean" > proof.txt
python3 "$here/ambiguity.py"
