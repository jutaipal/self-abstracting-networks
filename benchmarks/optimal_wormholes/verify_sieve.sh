#!/usr/bin/env bash
# Run from a checkout with Lean 4.16.0 on PATH. Explicitly download data only if requested.
set -euo pipefail
cd "$(dirname "$0")"
: "${SAN_SC_ROOT:?set an absolute path to the SAN checkout at 41801dd5bbe041eac103088316e57b7ab75698a1}"
export PYTHONPATH="$SAN_SC_ROOT" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
src=${1:?input CSV path or --fetch}
out=${2:-sieve_run}
mode=${3:-full}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
here=$PWD
(cd "$SAN_SC_ROOT" && nohup sha256sum -c "$here"/{wave_sc,layer1}.sha256)
if [[ "$src" == --fetch ]]; then
  src="$work/data.csv"
  url="https://raw.githubusercontent.com/reddyprasade/Machine-Learning-Problems-DataSets/d9d8bc1858a7073cf1c18799d797491e9805ea2b/Regression/AirQualityUCI.csv"
  nohup curl --fail --location --silent --show-error "$url" -o "$src"
fi
if [[ -e "$out" ]]; then echo "Choose a fresh output path" >&2; exit 2; fi
mkdir -p "$out"
export LEAN_PATH="$work"
for mod in PeelingPrice SieveOption; do
  nohup lean -DwarningAsError=true -o "$work/$mod.olean" "$mod.lean"
done
nohup lean -DwarningAsError=true SieveAudit.lean > "$out/axioms.txt"
if [[ "$mode" == full ]]; then
  nohup python3 sieve_fit.py "$src" "$out"
  nohup python3 sieve_search.py "$src" "$out"
  nohup python3 sieve_fast.py "$src" "$out" > "$out/fast.log"
  nohup python3 sieve_refit.py "$src" "$out" > "$out/refit.txt"
  nohup python3 sieve_live.py "$src" "$out" > "$out/live.txt"
  nohup python3 sieve_meter.py "$src" "$out" > "$out/meter.txt"
  nohup python3 sieve_drift.py "$src" "$out" > "$out/drift.txt"
  cat "$out"/{fast.log,refit.txt,live.txt,meter.txt,drift.txt}
  for name in manifest.tsv geometry.json terms.json {CO,NOx,NO2}_{scores,pred}.tsv policies.tsv language.tsv comparators.tsv interactions.tsv peeling.tsv shape.tsv shape_predictions.tsv direct.tsv withdrawal.tsv fresh.tsv fresh_predictions.tsv adaptive.tsv queries.tsv periods.tsv recalibration.tsv recalibrated_predictions.tsv; do
    cmp "sieve_results/$name" "$out/$name"
  done
elif [[ "$mode" == audit ]]; then
  cp sieve_results/{peeling,policies,direct}.tsv "$out/"
  cp sieve_results/{CO,NOx,NO2}_{scores,pred}.tsv "$out/"
else
  echo "Choose full or audit" >&2; exit 2
fi
nohup lean -DwarningAsError=true --run SieveGrid.lean "$out/peeling.tsv" > "$out/grid.tsv" 2> "$out/grid_check.txt" || { cat "$out/grid_check.txt"; exit 1; }
nohup python3 sieve_audit.py "$src" "$out" > "$out/check.txt"
cat "$out"/{grid_check,check}.txt
for n in check.txt grid.tsv comparison.tsv grid_check.txt;do cmp "$out/$n" "sieve_results/$n";done
