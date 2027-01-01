#!/usr/bin/env bash
# Start under nohup. Never overwrite committed scores.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
mode=${1:-quick}
cache=${2:-"$root/.cache/injection"}
mkdir -p "$cache"
cache=$(cd "$cache" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$cache/upstream:$cache/upstream/pwm500:$root:$here${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d "$cache/replay.XXXXXXXX")
echo "Replay outputs in $work"
cd "$work"
mkdir results
function run_logged() {
    date -u
    echo "Running $*"
    "$@"
}
function compare_run() {
    local stem=$1
    gzip -dc "$here/results/$stem.tsv.gz" | cmp - "results/$stem.tsv"
    gzip -9cn "results/$stem.tsv" >"results/$stem.tsv.gz"
    echo "Verified every $stem row"
}
function compare_panel() {
    local name=$1 stem=$2
    for ext in tsv json; do
        if [[ -f "$here/results/$name.raw.tar.gz" ]]; then
            tar -xzOf "$here/results/$name.raw.tar.gz" "$name/$stem.$ext" | cmp - "results/$name/$stem.$ext"
        else
            cmp "$here/results/$name/$stem.$ext" "results/$name/$stem.$ext"
        fi
    done
    echo "Verified $name panel $stem scores, hashes and choices"
}
if [[ "$mode" != quick && "$mode" != audit && "$mode" != full ]]; then
    echo "Usage: bash replay.sh quick|audit|full [cache]" >&2
    exit 2
fi
run_logged python -m unittest -v test_admission test_design test_active test_loop
run_logged python "$here/vc_trial.py" results/dev.tsv --pilot
cmp results/dev.tsv "$here/results/dev.tsv"
if command -v lean >/dev/null; then
    cp "$here/"*.lean .
    export LEAN_PATH="$PWD"
    run_logged lean -o JointAdmission.olean JointAdmission.lean
    run_logged lean -o SymmetricTransfer.olean SymmetricTransfer.lean
    run_logged lean -o CompensatingTail.olean CompensatingTail.lean
    run_logged lean -o OrbitTransfer.olean OrbitTransfer.lean
    lean CheckAll.lean >results/axioms.txt
    cmp results/axioms.txt "$here/results/axioms.txt"
    if grep -Eq 'sorryAx|Classical.choice' results/axioms.txt; then exit 1; fi
else
    echo "Lean unavailable. Proof replay skipped."
fi
if [[ "$mode" == quick ]]; then echo "Quick checks passed"; exit 0; fi
for item in pwm loop pool spectral; do run_logged bash "$here/prepare_$item.sh" "$cache"; done
run_logged python -m unittest -v test_boundaries
run_logged python "$here/spectral_trial.py"
compare_run spectral
run_logged python "$here/batch_ir_trial.py"
compare_run batch_ir
cp "$here/results/pwm.raw.tar.gz" results/
run_logged python "$here/fallback.py"
for stem in fallback fallback.summary fallback.control; do
    cmp "results/$stem.tsv" "$here/results/$stem.tsv"
done
run_logged python "$here/audit_screen.py" results/exploration.tsv
cmp results/exploration.tsv "$here/results/exploration.tsv"
run_logged python "$here/vc_trial.py" results/confirm.tsv --workers 1
compare_run confirm
run_logged python "$here/vc_report.py"
run_logged python "$here/tight.py" results/tight.tsv
compare_run tight
run_logged python "$here/tight_report.py"
run_logged python "$here/graph_trial.py" results/graph.tsv
compare_run graph
run_logged python "$here/graph_report.py"
run_logged python "$here/active_trial.py" results/active.tsv
compare_run active
run_logged python "$here/active_report.py"
run_logged python "$here/loop_trial.py"
compare_run loop
cmp results/loop_stress.tsv "$here/results/loop_stress.tsv"
cmp results/nonlinear.tsv "$here/results/nonlinear.tsv"
run_logged python "$here/reflection_trial.py" results/reflection.tsv
compare_run reflection
run_logged python "$here/reflection_report.py"
for stem in confirm tight graph active reflection; do
    for end in summary paired; do
        cmp "results/$stem.$end.tsv" "$here/results/$stem.$end.tsv"
    done
done
if [[ "$mode" == audit ]]; then
    run_logged python "$here/pwm_trial.py" "$cache/data/jaspar.txt" results/pwm --end 1
    compare_panel pwm 60201
    run_logged python -c "from batch_trial import trial;from pathlib import Path;import sys;p=Path('results/batch');p.mkdir();trial(sys.argv[1],60701,p,False)" "$cache/data/jaspar.txt"
    compare_panel batch 60701
else
    run_logged python "$here/pwm_trial.py" "$cache/data/jaspar.txt" results/pwm
    run_logged python "$here/batch_trial.py" "$cache/data/jaspar.txt" results/batch
    for name in pwm batch; do
        run_logged python "$here/sequence_report.py" "$name"
        for end in summary.tsv paired.tsv raw.tar.gz; do
            cmp "results/$name.$end" "$here/results/$name.$end"
        done
    done
fi
date -u
echo "Verified $mode replay"
