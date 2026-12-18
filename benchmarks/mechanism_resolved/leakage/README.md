# Homology leakage: does it explain MR001, and whom does it help?

Tests the claim of [Rafi et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.22.634321v2)
that homology between training and test inflates sequence-to-function evaluation, against the
methods compared here. MR001 as published has no leakage: test sequences are drawn fresh and
functional recovery is measured on a causal intervention panel, which a memorised training
association cannot score on. `leakage.py` adds leakage deliberately, of both kinds:

- **train redundancy** — a third of the training set is near-duplicate copies (4 of 80 bp mutated,
  about 95% identity) of other training sequences, each with its own noise draw. Tests whether
  `bank()`'s variance-stabilised score, which assumes independent samples, is miscalibrated by
  clustered duplicates.
- **test leakage** — half the test set is near-duplicate copies of training sequences; the rest is
  homology-free. Scores are reported per stratum, as the paper recommends.

Every target is recomputed from the sequence's own motif content after mutation, so function is
free to diverge; nothing is copied but the sequence. `overfit_nn` (1-nearest neighbour by Hamming
distance, predicting that neighbour's measured y) is the memorisation baseline.

Mean of seeds 51001/51002, n=6000 training.

| config | method | excess clean | excess leak | motifs /40 | null RMS |
|---|---|---|---|---|---|
| no leakage | recursive64 | 0.12 | 0.12 | 40.0 | 0.17 |
| no leakage | mini_ag | 7.42 | 7.75 | 6.0 | 1.02 |
| test leakage | overfit_nn | 29.22 | 8.95 | 0.0 | 0.00 |
| test leakage | recursive64 | 0.12 | 0.11 | 40.0 | 0.18 |
| test leakage | conditional | 4.29 | 3.58 | 12.0 | 0.06 |
| test leakage | mini_ag | 7.35 | 5.11 | 5.0 | 0.96 |
| train redundancy | recursive64 | 0.11 | 0.13 | 40.0 | 0.14 |
| train redundancy | mini_ag | 7.93 | 7.92 | 3.5 | 0.90 |

- **Leakage does not explain the MR001 result.** Train redundancy leaves the network where it was
  (excess 7.42 to 7.93, motifs 6.0 to 3.5). The failure diagnosed in `../mini_ag/diagnostics/`
  stands on its own.
- **The paper's effect reproduces.** On the leaky stratum the network's excess MSE falls from 7.35
  to 5.11 while functional recovery stays at 5 of 40: a better score with no more mechanism.
  `overfit_nn` confirms the stratum is exploitable by memorisation alone (29.22 to 8.95).
- **Features-first is immune in both directions.** `recursive64` scores identically on the two
  strata and is unmoved by duplicate clusters, holding 40/40 and all ten rarest. With 65 parameters
  over global k-mer presence it cannot store a sequence, so leakage has nothing to reward, and the
  planted motifs still dominate the screening statistic under clustering.
- **Capacity is what leakage rewards, so the conditional prototype is the one at risk.** It gains
  from test leakage (4.29 to 3.58) and selects 186 to 248 false k-mers of about 768 terms. Context
  splitting shrinks the sample behind each term, which is where duplicate clusters inflate a score;
  it needs a leakage-aware significance threshold.

Consequence for the real-data plan: if homology inflates network scores on real MPRA benchmarks,
published network-versus-simple-model comparisons are biased toward the network, and any real-data
validation here should use homology-aware splits with stratified reporting.

Caveats: the homology model is 4 random substitutions in 80 bp, with no indels or repeat families,
and divergence occurs only when a substitution destroys a motif. Two seeds. Validation is kept
homology-free throughout, so leaky model selection is not tested.
