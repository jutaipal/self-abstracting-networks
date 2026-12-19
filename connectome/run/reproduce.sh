#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p models tables
g++ -O3 -shared -fPIC count.cpp -o count.so
python source.py
for animal in worm fly; do
    for seed in {8101..8106}; do
        python train.py "$animal" "$seed"
    done
done
python mine.py
python allann.py
python grow.py
python delta.py
python concentration.py
python bridge.py
python mlp.py
python summary.py
python verify.py
python report.py
