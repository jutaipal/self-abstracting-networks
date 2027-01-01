#!/usr/bin/env bash
# Run from repository root. Arguments are the approved data tree and output folder.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=benchmarks/urhasa/voice/multisinger/sharing
package=benchmarks.urhasa.voice.multisinger.sharing
root=$1
out=$2
mkdir -p "$out"
for module in vowels attacks contrasts listen; do
    echo "Running $module"
    nohup python -u -m "$package.$module" "$root" "$out" > "$out/$module.log" 2>&1
done
for f in folds inventory vowels attacks contrasts gated c-key v-key c-offsets v-offsets; do
    cmp "$out/$f.json" "$base/$f.json"
done
echo "Reproduced all transfer comparisons and audition digests"
nohup python -m "$package.score" "$out" > "$out/audition.json" 2>"$out/score.log"
cmp "$base/audition.json" "$out/audition.json"
echo "Reproduced listening scores and paired preview"
