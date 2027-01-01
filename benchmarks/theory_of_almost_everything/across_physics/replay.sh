#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root/..:$root/../deps"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/cross"
unset TAE_SNAPSHOT
case "${1:-raw}" in
raw) bash prepare.sh; ln -s "$root/../raw" "$work/raw"; ln -s "$root/raw" "$work/cross/raw";;
snapshot) sha256sum -c <(grep ' deps/' ../INPUTS.sha256 | sed 's|  deps/|  ../deps/|');;
*) echo "Choose raw or snapshot" >&2; exit 1;;
esac
cp ./*.py "$work/cross/"
cd "$work/cross"
if [[ "${1:-raw}" == snapshot ]]; then
    export TAE_SNAPSHOT="$root/results"
fi
python experiment.py results
python edges.py
python check.py >results/verification.txt
for p in compression paths predictions splits; do
    gzip -dc "$root/results/$p.tsv.gz" | cmp - "results/$p.tsv"
done
for p in predict.json encode.json development.tsv;do cmp "$root/dev/$p" "results/$p";done
for p in results/*.bin results/trees.tsv results/verification.txt;do cmp "$p" "$root/$p";done
python edges.py results/combined.bin >decoded.tsv
head -n3 results/verification.txt
echo "Matched archive"
