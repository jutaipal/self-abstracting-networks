#!/usr/bin/env bash
# Pass paths or --fetch for the four fresh sources and prior Beijing archive.
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_PAIR_ROOT:?absolute SAN checkout at a610fe019b8f160690f7d9ad932c3b54e1f0d81c}"
export PYTHONPATH="$SAN_PAIR_ROOT" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
fresh="${1:?directory containing the four zipped UCI sources, or --fetch}"
old="${2:?Beijing zip path, or --fetch}"
out="${3:?new output directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
grep '  san/' paired.sha256 > "$work/py.sha256"
(cd "$SAN_PAIR_ROOT" && nohup sha256sum -c "$work/py.sha256")
if [[ "$fresh" == --fetch ]]; then
  fresh="$work"
  for name in 560/seoul+bike+sharing+demand 492/metro+interstate+traffic+volume 374/appliances+energy+prediction 849/power+consumption+of+tetouan+city; do
    nohup curl -fsSL --retry 2 "https://archive.ics.uci.edu/static/public/$name.zip" -o "$fresh/${name%%/*}.zip"
  done
fi
if [[ "$old" == --fetch ]]; then
  old="$work/beijing.zip"
  nohup curl -fsSL --retry 2 'https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip' -o "$old"
fi
nohup bash shift_build.sh "$work/build"
cmp "$work/build/shift_axioms.txt" shift_results/axioms.txt
nohup python3 shift_fit.py "$fresh" "$out" "$work/build/shift"
cmp "$out/locked.tsv" shift_results/locked.tsv
nohup python3 shift_evaluate.py "$fresh" "$out"
nohup python3 shift_summary.py "$out"
nohup python3 shift_history.py "$old" "$out"
for name in splits.tsv archive.tsv words.tsv input.txt decisions.txt cases.tsv baselines.tsv all_future.tsv summary.tsv history.tsv tight.tsv; do
  cmp "$out/$name" "shift_results/$name"
done
echo 'All deterministic tables and Lean decisions agree'
