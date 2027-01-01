#!/usr/bin/env bash
# Run from grammar_one with SAN root on PYTHONPATH under nohup.
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bin=$(mktemp -d)
trap 'rm -f "$bin/verify"; rmdir "$bin"' EXIT
g++ -std=c++17 -O3 sharing/exhaustive.cpp -o "$bin/verify"
sha256sum -c exceptions/REPLAY.sha256
python -m paired.freeze
python -m paired.design "$bin/verify"
sha256sum -c paired/LOCKED.sha256
python -m paired.check
python -m paired.acquire
sha256sum -c paired/CHOICES.sha256
python -m paired.score
python -m paired.unrestricted "$bin/verify"
python -m paired.unrestricted check
python -m paired.stop
python -m paired.guard
sha256sum -c paired/REPLAY.sha256
