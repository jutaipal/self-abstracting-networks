#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=${PWM500_HOME:-"$HOME/pwm500-runs"}
py=${PWM500_PYTHON:-"$work/venv/bin/python"}
src="$work/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
out=${REVISION_HOME:-"$HOME/pwm500-power"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
stage=${1:-pilot}
mode=${2:-independent}
case "$stage" in smoke|pilot|long) ;; *) echo 'Choose smoke, pilot or long'; exit 2;; esac
if [[ ! -x "$py" || ! -f "$src" ]]; then bash ../linux.sh smoke; fi
"$py" -u sequence.py smoke --mode "$mode" --source "$src" --out "$out" --device cpu
if [[ "$stage" != smoke ]]; then
    "$py" -u sequence.py "$stage" --mode "$mode" --source "$src" --out "$out"
fi
"$py" -u audit.py "$out/$mode/$stage"
