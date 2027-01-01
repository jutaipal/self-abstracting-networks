#!/usr/bin/env bash
# From this folder, nohup bash replay.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
root=$(cd ../.. && pwd)
base=$root/benchmarks/theory_of_almost_everything/across_physics/theory_gaps/decay
power=$base/crossover/power
prev=$power/weak/adaptive
other=benchmarks/optimal_wormholes/sieve_results
work=$(mktemp -d "$src/replay.XXXXXXXX")
echo "$work"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LEAN_PATH="$work"
compiler=${LEAN:-lean}
if [[ -n "${SIEVE_INPUTS:-}" ]]; then
    inputs=$(realpath "$SIEVE_INPUTS")
else
    inputs=$work/inputs
    mkdir -p "$inputs"
    load_sieve_tables() {
        while read -r hash name; do
            nohup git -C "$root" show "$1:$other/$name" > "$inputs/$name"
        done < "$src/$2"
    }
    load_sieve_tables 74a713b43ef2ef4b2d1dfcdd3abc24a540e1e741 INPUTS
    load_sieve_tables d694d430e1f29092ef0b22fa9bf53e7c1eaef4b4 LATER
fi
cd "$work"
if [[ ${1:-} == --simulate ]]; then
    # As in the earlier IRON replay, use the isolated pinned SAN dependencies.
    : "${PINNED:?Set PINNED to the pinned folder from the earlier adaptive replay}"
    export IRON=${IRON:-$base/crossover/iron}
    PYTHONPATH="$PINNED:$prev:$power/weak:$power:$base/crossover:$base:$power/refine" \
        nohup python -B -Werror::RuntimeWarning "$src/challenge.py"
else
    cp "$src/challenge.tsv" .
fi
for script in audit shared; do
    nohup python -B "$src/$script.py" "$inputs"
done
nohup python -B "$src/unions.py"
cp "$src"/{Core,Inspect,Shared,Unions}.lean .
nohup "$compiler" --version
for module in Core Measurements Counts; do
    nohup "$compiler" -DwarningAsError=true -o "$module.olean" "$module.lean"
done
for pair in Inspect:core Shared:shared Unions:union; do
    nohup "$compiler" -DwarningAsError=true "${pair%:*}.lean" > "${pair#*:}-check.txt"
done
nohup sha256sum -c "$src/CHECKSUMS"
