#!/usr/bin/env bash
# From the benchmark directory, provide an absolute CSV path or --fetch.
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_PAIR_ROOT:?set absolute path to SAN at a610fe019b8f160690f7d9ad932c3b54e1f0d81c}"
export PYTHONPATH="$SAN_PAIR_ROOT" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
here="$PWD"
(cd "$SAN_PAIR_ROOT" && nohup sha256sum -c "$here/paired.sha256")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nohup lean -DwarningAsError=true ArchiveCover.lean > "$tmp/proof"
cmp "$tmp/proof" archive_check.txt
nohup python3 paired_audit.py paired_results > "$tmp/check"
cmp "$tmp/check" paired_summary.txt
nohup python3 paired_cover.py paired_results "$tmp/cover.tsv"
cmp "$tmp/cover.tsv" paired_results/cover.tsv
if [[ "${1:-audit}" == audit ]]; then exit 0; fi
data="$1"
out="${2:?choose a new output directory}"
if [[ "$data" == --fetch ]]; then
  data="$tmp/air.csv"
  url="https://raw.githubusercontent.com/reddyprasade/Machine-Learning-Problems-DataSets/d9d8bc1858a7073cf1c18799d797491e9805ea2b/Regression/AirQualityUCI.csv"
  nohup curl --fail --location --silent --show-error "$url" -o "$data"
fi
mkdir "$out"
nohup python3 paired_run.py "$data" "$out" fixture
for track in hourly daily; do
  nohup python3 paired_run.py "$data" "$out/work" "$track"
done
cmp sieve_results/manifest.tsv "$out/work/manifest.tsv"
nohup python3 paired_audit.py "$out/results" "$out/work"
for f in scores.tsv programs.tsv picks.tsv; do cmp paired_results/"$f" "$out/results/$f"; done
nohup python3 paired_fixed.py "$data" "$out/results/fixed.tsv"
cmp paired_results/fixed.tsv "$out/results/fixed.tsv"
nohup python3 paired_core.py "$data" "$out/results" "$out/results/core.tsv"
cmp paired_results/core.tsv "$out/results/core.tsv"
nohup python3 paired_padding.py "$data" "$out/results" "$out/results/padding.tsv"
cmp paired_results/padding.tsv "$out/results/padding.tsv"
