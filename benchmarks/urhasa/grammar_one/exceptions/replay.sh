#!/usr/bin/env bash
# From grammar_one with SAN root on PYTHONPATH, run under nohup.
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bin=$(mktemp -d)
trap 'rm -f "$bin/verify" "$bin/cert"; rmdir "$bin"' EXIT
g++ -std=c++17 -O3 sharing/exhaustive.cpp -o "$bin/verify"
g++ -std=c++17 -O3 exceptions/certificates.cpp -o "$bin/cert"
python -m exceptions.learn
sha256sum -c exceptions/LOCKED.sha256
python -m exceptions.score
python -m exceptions.design "$bin/verify"
python -m exceptions.anomaly freeze
python -m exceptions.anomaly "$bin/cert"
python -m exceptions.fit_new
sha256sum -c exceptions/DESIGNS.sha256
python -m exceptions.numerical
python -m exceptions.explain
python -m exceptions.budget
python -m exceptions.screen
sha256sum -c exceptions/REPLAY.sha256
