# Self-abstracting networks — research snapshot v0.1.0

Goal: discover simpler reusable computational representations while preserving supported particular features, reducing sampling noise and improving real-world prediction. Search efficiency is secondary to representational complexity and generalisation.

## Contents
- `archive/`: earlier experimental Python scripts, Lean prototypes, raw TSV outputs and traces, preserved with their original filenames. Includes positive, negative, and incomplete pilot experiments. The earlier wake–sleep ZIP is retained and its scripts also extracted.
- `experiments/wake_sleep_shared_head.py`: latest multi-output low-rank-plus-sparse-residual wake–sleep experiment. Sleep uses cumulative sufficient statistics, not individual samples. Compares ridge, pruning, retrospective factorisation, random restarts and alternating optimisation. The feature map is fixed; this is not a full end-to-end self-abstracting network.
- `results/wake_sleep_shared_head.tsv`: latest experimental outputs, with seeds, penalties, validation and test metrics, parameter counts and exact expansion checks.
- `SHA256SUMS`: checksums of the preserved source and result files.

## Run the latest experiment
From the repository root, in a Python virtual environment:

```sh
python -m pip install numpy scikit-learn
OPENBLAS_NUM_THREADS=1 python experiments/wake_sleep_shared_head.py
```

This overwrites the latest TSV; save the original first if necessary. The archive scripts are exploratory and may have hardcoded paths, differing dependencies or incomplete runs. Run each from `archive/` as appropriate after inspecting its source and command-line options. `requirements.txt` lists common dependencies across the archive, not a fully locked environment. No claim is made that every historical experiment has been independently rerun or that all prior summary statistics have been audited. The Lean files may require a separate Lean environment.

## Research direction
Alternate wake (external learning) and sleep (graph expansion, algebraic rewrites, primitive discovery, overlapping subspace search, residual simplification). Compare against strong fixed-model, pruning and random-search controls. Select with independent validation; preserve held-out test data. Aim to minimise supported prediction loss plus a description-length penalty, with no direct reward for abstraction level. Parameter counts are currently proxies for description length. Real-world predictive gains remain unestablished.

Suggested repository name: `self-abstracting-networks`; keep private initially. No license has been assigned in this snapshot.
