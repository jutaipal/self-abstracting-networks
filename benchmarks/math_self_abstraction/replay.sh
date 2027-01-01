#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=${1:-replication}
mkdir -p "$out"
nohup gcc -O3 -fPIC -shared -Wall -Wextra -Werror price.c -o price.so
nohup python3 -m unittest -v test_math > "$out/tests.log" 2>&1
nohup python3 run.py --out "$out"
nohup python3 check_forms.py "$out"
nohup python3 barrier.py "$out"
nohup python3 routing.py "$out"
nohup python3 compositions.py "$out"
nohup python3 transfer.py "$out"
nohup python3 teach.py "$out"
nohup python3 summarise.py "$out"
