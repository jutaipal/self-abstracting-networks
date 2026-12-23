#!/usr/bin/env bash
# Resumable launcher for the detector-gradient feedback experiment.
# Repeating the same command resumes: finished jobs are skipped and an interrupted
# fit restarts from its last epoch checkpoint, feedback state included.
set -euo pipefail
cd "$(dirname "$0")"
work=${PWM500_HOME:-"$HOME/pwm500-runs"}
py=${PWM500_PYTHON:-"$work/venv/bin/python"}
src="$work/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
out=${FEEDBACK_HOME:-"$HOME/pwm500-feedback"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
stage=${1:-pilot}
mode=${2:-independent}
case "$stage" in smoke|pilot|long) ;; *) echo 'Choose smoke, pilot or long'; exit 2;; esac
# Builds the pinned environment and fetches the motif release on first use only.
if [[ ! -x "$py" || ! -f "$src" ]]; then bash ../linux.sh smoke; fi
"$py" -u test_feedback.py
"$py" -u run_feedback.py smoke --mode "$mode" --source "$src" --out "$out" --device cpu
if [[ "$stage" != smoke ]]; then
    "$py" -u run_feedback.py "$stage" --mode "$mode" --source "$src" --out "$out"
fi
"$py" -u audit.py "$out/$mode/$stage"
