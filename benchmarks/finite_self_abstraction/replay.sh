#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:?Supply a local SAN clone containing commit 3b16b4f}" && pwd)
work=$(mktemp -d)
printf 'Replay directory (kept on exit) is %s\n' "$work"
rev=3b16b4f3c7b09c93dc23501dc93983f0d991ddaf
git -C "$src" archive "$rev" -- san experiments/run_hasa_2x2_synthetic_benchmark.py adversarial_self_abstractor/proofs/HASADirectingTheory.lean | tar -x -C "$work"
git -C "$src" show "$rev":results/hasa_2x2_synthetic_falsification.json >"$work/published.json"
git -C "$src" show "$rev":results/hasa_megascale_retrospective_benchmark.json >"$work/protein.json"
cp "$here"/*.py "$here"/FiniteAbstraction.lean "$work/"
cd "$work"
mkdir -p results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
run_check(){
    local label=$1
    shift
    echo "Running $label"
    if ! nohup "$@" > "$label.log" 2>&1; then
        cat "$label.log" >&2
        return 1
    fi
}
run_check run python3 experiments/run_hasa_2x2_synthetic_benchmark.py
for check in review bridges ordering verify_order catalogue conclusions; do
    label="$check"
    if [ "$check" = verify_order ]; then label=matched; fi
    run_check "$label" python3 "$check.py"
done
run_check compare python3 compare.py published.json results/hasa_2x2_synthetic_falsification.json
run_check audit_cost python3 audit_cost.py protein.json
cat compare.log matched.log conclusions.log audit_cost.log
echo "Done. Independent outputs are in $work. See README for optional Lean verification."
