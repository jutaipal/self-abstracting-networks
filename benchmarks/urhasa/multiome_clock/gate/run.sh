#!/usr/bin/env bash
# From the SAN root. Use a fresh output directory and preserve the input files.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=benchmarks/urhasa/multiome_clock
g=$d/gate
w=${1:?raw and panel directory}
out=${2:?new output directory}
mode=${3:-all}
python3 "$d/eb_ids.py"
case "$mode" in
    all)
        python3 "$d/download.py" "$w"
        (cd "$w" && sha256sum -c -) < "$d/sources.sha256"
        bash "$d/stream.sh" "$w"
        python3 "$d/prepare.py" "$w" both
        head -8 "$w/panel/qc.tsv" | cmp - "$g/embryoid.tsv"
        python3 "$d/cache.py" "$w" NE nested
        python3 "$d/cache.py" "$w" EB gate
        ;;
    prepared|verify) ;;
    *) echo 'Expected all, prepared or verify' >&2; exit 2 ;;
esac
if [[ "$mode" != verify ]]; then
    mkdir "$out"
    python3 "$g/decide.py" "$w" "$w" "$out/primary" "$g/discovery"
    cmp "$g/results/predictions.sha256" "$out/primary/frozen/predictions.sha256"
    python3 "$g/assess.py" "$w" "$out/primary/frozen" "$out/primary/eval"
    python3 "$d/fit.py" "$w" "$out/original" both
    python3 "$d/score.py" "$w" "$out/original" "$out/scores"
    python3 "$g/amplitude.py" "$w" "$w" "$out/posthoc" "$g"
fi
cmp "$g/original.sha256" "$out/original/freeze.sha256"
(cd "$out/original" && sha256sum -c -) < "$g/original.sha256"
cmp "$g/results/predictions.sha256" "$out/primary/frozen/predictions.sha256"
(cd "$out/primary/frozen" && sha256sum -c -) < "$g/results/predictions.sha256"
for f in "$g"/rerun/*; do
    name=${f##*/}
    case "$name" in
        transfer*) cmp "$f" "$out/original/$name" ;;
        *) cmp "$f" "$out/scores/$name" ;;
    esac
done
for f in "$g"/results/*; do
    name=${f##*/}
    case "$name" in
        scale*) cmp "$f" "$out/posthoc/$name" ;;
        *.tsv) cmp "$f" "$out/primary/eval/$name" ;;
        *) cmp "$f" "$out/primary/frozen/$name" ;;
    esac
done
python3 "$g/audit.py" "$w" "$g" "$out/summary.json"
cmp "$g/summary.json" "$out/summary.json"
echo 'Original rerun, locked experiment, scale follow-up and audit verified.'
