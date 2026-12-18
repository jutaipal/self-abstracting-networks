#!/usr/bin/env bash
# Install hashFrag from pinned upstream and NCBI BLAST+ first.
# Run experiment.py 43001 to generate FASTA splits. Only use a novel
# validation/test split for selection; filtering is a diagnostic.
set -euo pipefail
cd "${1:-audit}"
for split in val_clean val_leak test_clean test_leak int0 int1; do
  hashFrag filter_existing_splits --train-fasta-path train_full.fa \
    --test-fasta-path "${split}_full.fa" -w 7 -m 3600 -e 100 \
    -t 60 -T 2 -o "hashfrag_${split}" --force
done
# Also inspect val/test cross-homology (validation is part of model selection).
hashFrag filter_existing_splits --train-fasta-path val_clean_full.fa \
  --test-fasta-path test_clean_full.fa -w 7 -m 800 -e 100 -t 60 -T 2 \
  -o hashfrag_val_test --force
