#!/usr/bin/env bash
set -euo pipefail
# Execute from benchmarks/dream/scale/spectrum_assay.
cp ../dream_scale_data.py .
cp ../dream_position_results.fixed.json fixed.json
cp ../spectrum/{predict.cpp,replay.py,spectrum.py,corrections.npz,inputs.sha256} .
cp ../assay/score_assay.py .
mkdir -p data/{test_subset_ids,public_leaderboard_ids}
base=https://huggingface.co/datasets/HuggingFaceBio/random-promoter-dream-2022/resolve/095ecf8da1e69d70c21812af809df7b19c7d8a84/supervised
for file in train-00000-of-00002.parquet train-00001-of-00002.parquet validation-00000-of-00001.parquet test-00000-of-00001.parquet; do
    if [[ ! -f "data/$file" ]]; then curl -fL --retry 2 "$base/$file" -o "data/$file"; fi
done
base=https://raw.githubusercontent.com/de-Boer-Lab/random-promoter-dream-challenge-2022/f7b2e197f673319aaae3ef460b7f9980f74304af/data
for file in test_subset_ids/{all_SNVs_seqs,all_random_seqs,challenging_seqs,high_exp_seqs,low_exp_seqs,motif_perturbation_seqs,motif_tiling_seqs,yeast_seqs}.csv public_leaderboard_ids/{SNVs,challenging,high,low,motif_perturbation,motif_tiling,random,yeast}_exp_indices.json; do
    if [[ ! -f "data/$file" ]]; then curl -fL --retry 2 "$base/$file" -o "data/$file"; fi
done
grep '  data/' inputs.sha256 | sha256sum -c -
python dream_scale_data.py --train data/train-00000-of-00002.parquet data/train-00001-of-00002.parquet --test data/test-00000-of-00001.parquet --out scaled.npz --n 340000
