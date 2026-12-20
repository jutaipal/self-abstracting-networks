#!/usr/bin/env bash
# From a checkout of sahu-residual-power. CPU only. Requires NumPy and SciPy.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="${R017_RUN:-$PWD/run_r017}"
mkdir -p "$root/inputs" "$root/cache"
source_url=https://raw.githubusercontent.com/jutaipal/autoseed/dbb14893464d0832880b303a3ed411544980a7d1
for name in STARRseq_promoter_80bp.seq 80bpshuffled.seq; do
    if [[ ! -f "$root/inputs/$name" ]]; then
        curl -fLsS --retry 2 "$source_url/$name" -o "$root/inputs/$name.tmp"
        mv "$root/inputs/$name.tmp" "$root/inputs/$name"
    fi
done
seed=${SEED:-9170}
reps=${REPS:-1024}
power=${POWER_REPS:-10000}
out="$root/results_${seed}_${reps}_${power}"
mkdir -p "$out"
echo "1/4  Testing and computing power targets"
python -m unittest test_residual_power
python residual_power.py --out "$out"
opts=()
if [[ -f "$root/cache/.ready" ]]; then opts=(--reuse); fi
echo "2/4  Checking input hashes, sequence matches and locked losses"
python -u residual_design.py "$root/inputs" --out "$out" --cache "$root/cache" "${opts[@]}"
echo "3/4  Removing neighbours for the sensitivity analysis"
python -u similarity_sensitivity.py "$root/inputs" --out "$out" --cache "$root/cache"
touch "$root/cache/.ready"
echo "4/4  Simulating paired labels and evaluating shrinkage"
python -u residual_simulation.py --out "$out" --cache "$root/cache" --reps "$reps" --power-reps "$power" --seed "$seed"
echo "Results in $out"
