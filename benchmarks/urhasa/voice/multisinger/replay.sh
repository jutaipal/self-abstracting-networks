#!/usr/bin/env bash
# From SAN repo root. Local trees for Matteo, Yin and Martin under $1.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=benchmarks/urhasa/voice/multisinger
p=benchmarks.urhasa.voice.multisinger
input=$1
out=$2
mkdir -p "$out"
nohup python -m "$p.data" "$input" > "$out/units.json" 2>"$out/data.log"
cmp "$base/units.json" "$out/units.json"
nohup python -m "$p.train" "$input" "$out" > "$out/train.log" 2>&1
for f in validation profile; do cmp "$base/$f.json" "$out/$f.json"; done
nohup python -m "$p.adapt" "$input" "$out" > "$out/adapt.log" 2>&1
for f in voices key conditioned; do cmp "$base/$f.json" "$out/$f.json"; done
echo "Reproduced all three voice profiles and all comparisons."
nohup python -m "$p.preview" "$out" > "$out/preview.json" 2>"$out/preview.log"
cmp "$base/preview.json" "$out/preview.json"
echo "Reproduced the audition and embedded notices."
