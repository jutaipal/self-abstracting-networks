#!/usr/bin/env bash
# Run from repo root with WORLD_SRC pointing at the pinned WORLD src directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=${1:?80 unmodified local tracks}
raw=${2:?additional sources including metadata and Xi}
milk=${3:?Milk root containing D4}
out=${4:?new output path}
b=benchmarks/urhasa/voice/multisinger/phrases
pkg=benchmarks.urhasa.voice.multisinger.phrases
mkdir "$out"
bash "$b/build.sh" "$out/voice.so"
mkdir "$out/grid"
cp "$out/voice.so" "$out/grid/"
python -m "$pkg.analysis" "$root" "$raw" "$out/grid"
python -m "$pkg.cepstra" "$root" "$raw" "$out"
for k in style alignment; do cmp "$out/grid/$k.json" "$out/$k.json"; done
python -m "$pkg.preview" "$root" "$out"
python -m "$pkg.external" "$root" "$raw" "$milk" "$out"
python -m "$pkg.analyse_results" "$out"
python -m "$pkg.prosody" "$raw" "$out"
python -m "$pkg.colour" "$root" "$out"
python -m "$pkg.holdouts" "$root" "$out"
python -m "$pkg.held_summary" "$out"
python -m "$pkg.refine" "$root" "$out"
for k in refine extra_key style alignment development generation external audition summary motion colour holdouts held_key held_summary; do
    cmp "$b/$k.json" "$out/$k.json"
done
echo 'All frozen machine records matched. Listening notes are inputs.'
