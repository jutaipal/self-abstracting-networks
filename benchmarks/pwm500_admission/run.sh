#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
cache=${1:-"$root/.cache/injection"}
dest=${2:-"$root/.cache/pwm500-fresh"}
workers=${3:-2}
mkdir -p "$dest" "$cache"
cache=$(cd "$cache" && pwd)
dest=$(cd "$dest" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$cache/upstream:$cache/upstream/pwm500:$root:$root/benchmarks/replicated_injection:$here${PYTHONPATH:+:$PYTHONPATH}"
bash "$root/benchmarks/replicated_injection/prepare_pwm.sh" "$cache"
export here cache dest
if [[ -n "$(find "$dest" -maxdepth 1 -name '*.tsv' -print -quit)" ]];then
    echo "Use a new directory to preserve the previous results" >&2
    exit 2
fi
seq 864101 864116 | xargs -n1 -P "$workers" bash -eu -c 'python "$here/trial.py" "$cache/data/jaspar.txt" "$1" "$dest"' run-panel
