#!/usr/bin/env bash
# Use a scratch copy of the polish folder and the data layout in README.md.
set -eu
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
sha256sum -c ../spectrum/inputs.sha256
cp ../dream_residual_{bank,model,leashed_model}.json .
g++ -std=c++17 -O3 -march=native -fPIC -fopenmp -shared scan.cpp -o scan.so
python ../dream_scale_data.py --train data/train-*.parquet --test data/test-00000-of-00001.parquet --n 340000 --out scaled.npz
python exclusions.py
python test_polish.py
case "${1:-replay}" in
  replay)
    python archive.py restore
    python archive.py check
    ;;
  train)
    python mechanics.py
    python train.py leash:1729 free:1729 spring:1729 spring_drag:1729 polish:1729 polish_drag:1729 kl_fixed:1729 kl_adaptive:1729 fast_kl_constant:1729
    for seed in 1729 9071; do
      for model in leash wide_tv free kl_wide kl_wide_polish kl_wide_drag; do
        python train.py "fast_${model}:${seed}"
      done
    done
    python static_only.py static
    python static_only.py static_high
    ;;
  *) echo 'expected replay or train' >&2; exit 2 ;;
esac
python evaluate_polish.py
python static_score.py
