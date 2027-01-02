#!/usr/bin/env bash
# Reproduce GSE276058 from raw GEO count matrices. Use a new output path.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=benchmarks/urhasa/multiome_clock
w=${1:?supply raw data directory}
out=${2:?supply new output path}
python3 "$d/download.py" "$w" NE
grep '  ms_' "$d/sources.sha256" | (cd "$w"; sha256sum -c -)
bash "$d/stream.sh" "$w"
python3 "$d/prepare.py" "$w" NE
cmp "$d/neural.tsv" "$w/panel/qc.tsv"
python3 "$d/cache.py" "$w" NE nested
bash "$d/replay.sh" "$w" "$out"
