#!/usr/bin/env bash
# Rebuild in temporary storage and compare it with the archived reference.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
bash prepare.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root/deps"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp ./*.py "$work/"
ln -s "$root/raw" "$work/raw"
cd "$work"
python search.py results
python stability.py results
python query.py --grid results/witness.tsv
python query.py --species Mg --e 10 >results/query_mg.json
python frontier.py
python dual.py
for n in assign cycles packets predictive descriptive stability catalogue; do
    gzip -9cn "results/$n.tsv" >"results/$n.tsv.gz"
    gzip -dc "$root/results/$n.tsv.gz" | cmp - "results/$n.tsv"
done
python message.py --build
python diagnose.py
python verify.py >results/verification.txt
for n in director.json development.tsv;do cmp "results/$n" "$root/dev/$n";done
for n in witness.tsv query_mg.json frontier.tsv dual.tsv design.bin theory100.bin pooled100.bin verification.txt diagnostic.tsv decoded.tsv summary.tsv;do
    cmp "results/$n" "$root/results/$n"
done
cat results/verification.txt
echo "Replay matched"
