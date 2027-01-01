#!/bin/bash
# From the urHASA root, pass the existing Milk bank root and an empty output directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
b=benchmarks/urhasa/voice/syllables
p=benchmarks.urhasa.voice.syllables
bank=$1
out=$2
mkdir -p "$out"
for pair in bank:manifest timing:timing resonance:resonance consensus:consensus discover:first hierarchy:hierarchy nuclei:nuclei synth:paths more:more
do
    name=${pair%:*}
    dest=${pair#*:}.json
    echo "Checking $name"
    nohup python -m "$p.$name" "$bank" "$out" > "$out/$dest" 2>>"$out/check.log"
    cmp "$out/$dest" "$b/$dest"
done
nohup python -m "$p.audition" "$out" >>"$out/check.log" 2>&1
nohup python -m "$p.disagreement" "$bank" "$out" >>"$out/check.log" 2>&1
cmp "$out/key.json" "$b/key.json"
cmp "$out/extra-key.json" "$b/extra-key.json"
nohup python -m "$p.decide" "$out" "$out" > "$out/decisions.json" 2>>"$out/check.log"
cmp "$out/decisions.json" "$b/decisions.json"
nohup python -m "$p.distribution" "$out" > "$out/distribution.json" 2>>"$out/check.log"
cmp "$out/distribution.json" "$b/distribution.json"
echo "Exact replay complete"
