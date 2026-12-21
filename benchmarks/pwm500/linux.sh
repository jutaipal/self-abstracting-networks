#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
stage=${1:-pilot}
if (( $# )); then shift; fi
case "$stage" in smoke|pilot|main|controls) ;; *) echo "Use smoke, pilot, main or controls" >&2; exit 2;; esac
work=${PWM500_HOME:-"$HOME/pwm500-runs"}
mkdir -p "$work"
exec 9>"$work/launcher.lock"
flock -n 9 || { echo "Another PWM500 job holds $work/launcher.lock" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
src="$work/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
digest=2a6c7c24afb0614ed418c9f02b68845adebf38f80f6cebabbcd5de804eaacb59
if [[ ! -f "$src" ]]; then
    curl --retry 3 -fsSL 'https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt' -o "$src.part"
    echo "$digest  $src.part" | sha256sum -c -
    mv "$src.part" "$src"
fi
echo "$digest  $src" | sha256sum -c -
release=d4dc9fd383b280e982201e0a812b8587a4ba0515
if [[ -z "${PWM500_PYTHON:-}" ]]; then
    envdir="$work/venv"
    if [[ ! -x "$envdir/bin/python" ]]; then
        python3 -m venv "$envdir" || { echo 'Please install python3-venv for your Python version and repeat' >&2; exit 1; }
    fi
    py="$envdir/bin/python"
    if [[ ! -f "$envdir/ready-$release" ]]; then
        "$py" -m pip install --upgrade pip
        "$py" -m pip install numpy==2.2.6
        "$py" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
        "$py" -m pip install "git+https://github.com/jutaipal/motifteach.git@$release"
        "$py" -c 'import numpy, torch, motifteach'
        touch "$envdir/ready-$release"
    fi
else
    py="$PWM500_PYTHON"
fi
"$py" -c 'import numpy, torch, motifteach; print("torch",torch.__version__,"numpy",numpy.__version__,"motifteach",motifteach.__version__,"cuda",torch.cuda.is_available(),flush=True)'
"$py" -u test_pwm.py "$src"
if [[ "$stage" == smoke ]]; then set -- --device cpu "$@"; fi
"$py" -u run.py "$stage" --source "$src" --output "$work/$stage" "$@"
