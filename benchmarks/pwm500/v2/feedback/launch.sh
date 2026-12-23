#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

work=${PWM500_HOME:-"$HOME/pwm500-runs"}
py=${PWM500_PYTHON:-"$work/venv/bin/python"}
src="$work/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
out=${FEEDBACK_OUT:-"$HOME/pwm500-v2-feedback"}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

stage=${1:-full}
mode=${2:-independent}
shift $(($# >= 2 ? 2 : $#))

case "$stage" in
    smoke|pilot|full) ;;
    *) echo "Usage: bash launch.sh [smoke|pilot|full] [independent|aligned|opposed] [extra runner args]" >&2; exit 2 ;;
esac
case "$mode" in
    independent|aligned|opposed) ;;
    *) echo "Mode must be independent, aligned, or opposed" >&2; exit 2 ;;
esac

if [[ ! -x "$py" || ! -f "$src" ]]; then
    bash ../../linux.sh smoke
fi

"$py" -u test_feedback.py "$src"
"$py" -u runner.py smoke --mode "$mode" --source "$src" --out "$out" --device cpu
"$py" -u audit.py "$out/$mode/smoke"

if [[ "$stage" != smoke ]]; then
    "$py" -u runner.py "$stage" --mode "$mode" --source "$src" --out "$out" --device cuda "$@"
    "$py" -u audit.py "$out/$mode/$stage"
fi
