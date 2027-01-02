#!/usr/bin/env bash
# From benchmarks/urhasa/grammar_one with repository root on PYTHONPATH.
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bin=$(mktemp -d)
trap 'rm -f "$bin/verify"; rmdir "$bin"' EXIT
g++ -std=c++17 -O3 sharing/exhaustive.cpp -o "$bin/verify"
sha256sum -c exceptions/REPLAY.sha256
python -m intervene.freeze
python -m intervene.device
python -m intervene.discover
python -m intervene.plan "$bin/verify"
sha256sum -c intervene/LOCKED.sha256
python -m intervene.evaluate
python -m intervene.transfer "$bin/verify"
python -m intervene.recheck
python -m intervene.null
sha256sum -c intervene/REPLAY.sha256
python -m unittest -q intervene.tests
