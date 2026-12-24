#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

work=${PWM500_HOME:-"$HOME/pwm500-runs"}
py=${PWM500_PYTHON:-"$work/venv/bin/python"}
src="$work/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
out=${RECURRENT_PWM500_OUT:-"$HOME/recurrent-abstraction-pwm500"}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

stage=${1:-pilot}
mode=${2:-independent}
shift $(($# >= 2 ? 2 : $#))

case "$stage" in
    smoke|pilot|full) ;;
    *) echo "Usage: bash launch.sh [smoke|pilot|full] [independent|aligned|opposed]" >&2; exit 2 ;;
esac
case "$mode" in
    independent|aligned|opposed) ;;
    *) echo "Mode must be independent, aligned, or opposed" >&2; exit 2 ;;
esac

mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "Another recurrent-abstraction PWM500 job holds $out/launcher.lock" >&2; exit 1; }

if [[ ! -x "$py" || ! -f "$src" ]]; then
    bash ../../pwm500/linux.sh smoke
fi

"$py" -m unittest -v test_seq_model.py
"$py" -u runner.py smoke --mode "$mode" --source "$src" --out "$out" --device cpu

if [[ "$stage" != smoke ]]; then
    "$py" -u runner.py "$stage" --mode "$mode" --source "$src" --out "$out" --device cuda "$@"
fi
