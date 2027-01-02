#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_PAIR_ROOT:?set to SAN checkout a610fe019b8f160690f7d9ad932c3b54e1f0d81c}"
export PYTHONPATH="$SAN_PAIR_ROOT" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
input="${1:?absolute path to UCI 501 zip or --fetch}"
out="${2:?new output directory}"
here="$PWD"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
grep '  san/' paired.sha256 > "$work/source.sha256"
(cd "$SAN_PAIR_ROOT" && nohup sha256sum -c "$work/source.sha256")
if [[ "$input" == --fetch ]]; then
  input="$work/data.zip"
  nohup curl -fsSL 'https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip' -o "$input"
fi
nohup bash load_build.sh "$work/build"
nohup python3 load_train.py "$input" "$out"
nohup "$work/build/route" "$out/problem.txt" > "$out/rules.txt"
cmp "$out"/{brute,rules}.txt
nohup python3 load_panel.py "$input" "$out"
nohup "$work/build/route" "$out/live.txt" > "$out/answers.txt"
nohup python3 load_compare.py "$out"
nohup python3 load_test.py "$input" "$out"
nohup python3 load_summary.py "$out"
nohup python3 load_recheck.py "$input" "$out"
for f in development.tsv train.tsv brute.txt locked.tsv transfer.tsv fixed.tsv evaluation.tsv reference.tsv programs.tsv; do
  cmp "$out/$f" "$here/load_results/$f"
done
