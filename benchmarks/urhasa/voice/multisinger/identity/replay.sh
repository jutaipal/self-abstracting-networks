#!/usr/bin/env bash
# From the repository root. Supply the directory of pinned WAVs and a new output path.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=${1:?source directory}
out=${2:?new output directory}
mkdir "$out"
b=benchmarks/urhasa/voice/multisinger/identity
for module in learn sequence experiment controls grade; do
    python -m "benchmarks.urhasa.voice.multisinger.identity.$module" "$root" "$out"
done
for stem in recognition orders steps key controls grading; do
    cmp "$out/$stem.json" "$b/$stem.json"
done
echo "All six frozen records reproduced."
