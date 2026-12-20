#!/usr/bin/env bash
set -euo pipefail
# Run from benchmarks/dream/scale/motifteach_pilot in a scratch checkout.
bash ../assay/fetch_inputs.sh
cp ../assay/score_assay.py .
cp -r data/test_subset_ids data/public_leaderboard_ids .
base=https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/fcf8cb8643fda2af712876264e8dfa20dfd92c07/benchmarks/dream/scale/polish
curl -fsSL "$base/exclusions.py" -o exclusions.py
test "$(git hash-object exclusions.py)" = 5ab4d26bb107ce3ee52ce36c30fa1f6b249d0706
python exclusions.py
base=https://raw.githubusercontent.com/jutaipal/motifteach/d4dc9fd383b280e982201e0a812b8587a4ba0515/motifteach
mkdir -p motifteach
for f in __init__.py filters.py formats.py teach.py; do curl -fsSL "$base/$f" -o "motifteach/$f"; done
test "$(git hash-object dream_residual_leashed_model.json)" = a2c0f97f00baefac7d63aa823ef18f21f47ab488
