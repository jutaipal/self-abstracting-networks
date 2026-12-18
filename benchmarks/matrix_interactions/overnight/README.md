# Overnight matrix benchmark

Same 256-column synthetic matrix generator and splits as the earlier benchmark. The original `train_matrix_cnn.py` is included unchanged. All data are generated locally; no download of training data is needed.

## Mac

```bash
python -m pip install numpy torch tqdm
caffeinate -i python overnight.py --hours 4 --device mps --out overnight_results
```

Run from this directory with the existing virtual environment active. The time budget is for this invocation (not per model). It is soft: the current epoch or short baseline operation and final saving can finish after the deadline. Use Ctrl-C once to request a graceful stop; allow the final save to complete. Repeat the same command to resume automatically from the saved checkpoints with another four-hour budget. Do not run two processes into the same output folder. Use `--out` with a new folder to change experiment settings or device. `--epochs` is the total per-neural-run epoch cap (default 10000). The default time slice is 45 seconds per neural run, with round-robin rotation. All seven explicit controls are fitted first on each of four seeds in two conditions, then 72 neural runs are rotated. This is a time-budgeted comparison, not a promise to reach 10000 epochs for each configuration. To concentrate on long training, use a separate directory and `--seeds 91001 --conditions enriched`. On CUDA use `--device cuda`, or use `--device auto` for automatic selection. Install a CUDA-enabled PyTorch build appropriate for your driver following pytorch.org. CPU is supported too.

## Designs

- Original CNN, CNN+attention, MLP at width 64 and weight decay .001.
- Smaller regularized CNN (16), attention (32), MLP (32), weight decay .1.
- Low-rank factorized quadratic model (rank 16, weight decay .01), a strong nonconvolutional control.
- Two hybrids, initialized from the conditional-discovery solution with an exactly zero-output free residual CNN or CNN+attention path (width 16); joint training updates both sparse coefficients and free path. This is a fixed feature bank + joint fit, NOT a complete iterative graph-rewriting self-abstraction algorithm.
- One-pass and recursive additive discovery, each with or without selected interactions; conditional feature/interaction discovery, wider recursive bank matched at 72 columns, oracle. The Python implementation caches pair subset sufficient statistics; reproduces reference predictions within floating-point accuracy, with different implementation/runtime.

## Outputs and counting

`leaderboard.tsv`, `means.tsv`, `manifest.json`, individual `summary.json`, `mechanisms.tsv`, `history.tsv` and `structure.json` (explicit methods) or `best.pt`/`last.pt` (neural runs). Check `errors.log` if present. The reported neural checkpoint is selected only by measured validation MSE, never test results. Test/true-effect metrics are logged after each slice for retrospective comparison; do not tune on these. `first_40_3_*` and `first_risk_01_*` refer to the first **recorded** validation-selected checkpoint reaching 40/40 main effects and 3/3 interactions, or noiseless IID excess MSE <=0.1. Blank means not observed within the budget, not impossible. A transient earlier success between reports may be missed. The explicit methods have a final checkpoint only. On natural data full recovery may be statistically impossible due to missing co-occurrences. In means.tsv, milestone means are conditional on reaching that target; the corresponding n_reached columns give coverage.

`estimated_fit_flops` is cumulative dominant arithmetic estimate, `best_fit_flops` is the estimate through the selected best epoch, and `optimizer_steps` counts completed mini-batch updates. One multiply-accumulate counts as two FLOPs; conv/linear/attention matrix operations estimated from tensor shapes, forward+backward approximated as three forwards. `validation_flops` separately estimates neural validation arithmetic. For explicit discovery, counted dense score passes, conditional candidate scores, Gram/cross-moment products, subset linear solves (LU-style 2/3 n^3 plus triangular solves) and validation predictions used in selection. Counts of candidate scores and linear solves are recorded separately. This is **not** a hardware counter: activations, pooling, normalization, sorting/indexing, optimizer overhead, memory transfers, Python overhead, checkpointing and some scalar operations are omitted or approximated; reported estimates are not exact or fully comparable to actual GPU instructions. Hybrid counts include initial conditional discovery, including its selection work. Report elapsed seconds alongside arithmetic estimates. Neural cumulative seconds include train + validation epoch time, excluding most setup/checkpoint/report time; explicit seconds include fitting and evaluation; global progress includes all wall time. Do not compare epochs to linear solves as equivalent operations.

CPU smoke test: all 16 designs ran on one enriched seed at reduced neural width 8 and one epoch; checkpoint loading also tested. No MPS or CUDA execution was available for verification. Optional quick smoke test: `python overnight.py --quick --device cpu --hours .05 --out smoke_results`. Full four-hour run not executed by the author. The original generator's training co-occurrence counts match the original reference.

Send `leaderboard.tsv`, `means.tsv`, `manifest.json` and ideally per-run `history.tsv` and `mechanisms.tsv` for analysis. Checkpoints may be large; no need to send those initially.
