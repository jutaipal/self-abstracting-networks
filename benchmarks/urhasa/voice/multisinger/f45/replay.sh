#!/usr/bin/env bash
# From the urHASA root, pass the approved bank tree, sharing audit directory and fresh output.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=benchmarks/urhasa/voice/multisinger/f45
module=benchmarks.urhasa.voice.multisinger.f45
mkdir -p "$3"
nohup python -m "$module.detect" "$1" "$2" "$3"
cmp "$base/predictions.json" "$3/predictions.json"
nohup python -m "$module.grade" "$1" "$2" "$3"
nohup python -m "$module.observer" "$1" "$3"
nohup python -m "$module.controls" "$3"
for name in grading observer controls; do cmp "$base/$name.json" "$3/$name.json"; done
echo "All four result files reproduced byte for byte."
