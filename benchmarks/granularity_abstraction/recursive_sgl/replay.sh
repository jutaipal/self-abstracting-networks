#!/usr/bin/env bash
# Invoke with nohup bash replay.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
work=$(mktemp -d)
printf 'Replay directory %s\n' "$work"
trap 'echo "Replay failed on line $LINENO" >&2' ERR
rc=6f0118bfa752ffbda6957c86f52aaa635c2d7545
if [[ -z ${SAN_RC:-} ]]; then
    export SAN_RC="$work/rc"
    mkdir -p "$SAN_RC/san/hasa" "$SAN_RC/san/guards"
    for p in san/hasa/director.py san/guards/kraft.py; do
        git show "$rc:$p" > "$SAN_RC/$p"
    done
fi
# context.py checks both hashes. Use a clean working directory.
if [[ -e scan.so ]]; then
    echo 'Existing scan.so, please use a clean checkout' >&2
    exit 1
fi
cc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared registers.c -o scan.so
trap 'rm -f ./scan.so' EXIT
python3 pilot.py "$work"
for f in frozen.json learning.json; do cmp "plan/$f" "$work/$f"; done
python3 challenges.py "$work"
python3 checks.py "$work"
for f in held.tsv LEADERBOARD.tsv shared_budget.tsv shift_probe.tsv challenges.tsv \
         audit.json challenge_predictions.json checks.json; do
    cmp "results/$f" "$work/$f"
done
echo 'Deterministic files match. Compare timings separately.'
