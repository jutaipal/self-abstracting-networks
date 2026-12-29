#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${1:-replay}"
cd "${1:-replay}"
python3 "$here/pilot.py" > exact.txt
python3 "$here/report.py" > summary.txt
python3 "$here/barriers.py" > barriers.txt
