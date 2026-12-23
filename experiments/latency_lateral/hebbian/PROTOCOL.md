# Hebbian lateral connections: protocol

Written and committed before the runs.

**Question.** Do weak lateral links between co-active units help a slow network share rules, beyond what the same links give when wired to the wrong partners?

**Rule.** Lateral weights are local and never trained by backprop. Each layer keeps a running covariance (rate .05 per step) of its settled activity. Row i of the lateral matrix is `alpha * g(corr_ij) / max(sum_j |g(corr_ij)|, 1)`, so every row sums to at most alpha in absolute value.

| Arm | g | Role |
|---|---|---|
| none | 0 | baseline |
| hebb | max(corr, 0) | excite co-active partners |
| hebb_shuf | same matrix, unit identities permuted | specificity control |
| signed | corr | also inhibit anti-correlated partners |
| signed_shuf | permuted | specificity control |
| anti | -max(corr, 0) | decorrelation |
| anti_shuf | permuted | specificity control |
| excite | uniform | amount of excitation without structure |

Alpha .3 (weak) and .9 (strong); wiring cost off and on (lambda .001); early-loss latency pressure on throughout. Everything else follows `../gradient_laterals/pilot.py`, 1500 steps. Lateral weights carry no wiring cost.

**Seeds, all new.** shared 1100-1115 (16), private 2100-2107 (8), permuted table 3100-3107 (8).

**Primary contrasts (2).** hebb minus hebb_shuf at alpha .3, shared task, test error interpolated at training loss .2 and sampled every 2 steps, without and with wiring cost. Holm-corrected over the two.

**Secondary.** The same contrast for signed and anti, alpha .9, final error, training loss .1, tasks private and perm, and the between-group share of unit tuning. Exact paired sign-flip tests, Benjamini-Hochberg over all secondary contrasts. Final error is not matched on training loss.

**Reading.** Support requires hebb to beat both hebb_shuf and none. Beating none alone would be an effect of excitation, not of Hebbian structure.
