# Conditional contradiction subspaces (2026-12-15)

Follow-up to [cross-replicated aversion](ick_cross_replicated.md). A contradiction that is inconsistent globally may be persistent conditionally. Rather than ignore it or retain individual observations, discover a compact applicability predicate.

## Implementation and reproduction

[Source](../experiments/ick_conditional_subspaces.js), [1920 individual evaluations](../results/ick_conditional_subspaces.tsv), [summary](../results/ick_conditional_subspaces_summary.tsv).

    node experiments/ick_conditional_subspaces.js 16 > results/ick_conditional_subspaces.tsv

Pure JS, no dependencies. 16 seeds, 48 or 120 training contexts, 40 separate selection, 40 confirmation, 128 clean test contexts. Each context has a six-dimensional Gaussian descriptor z and an observed 6x6 residual map (equivalent to orthogonal probes with independent Gaussian observation error on map entries, SD .25). Under rank1 nuisance, each context gets a new independently oriented rank-one perturbation of singular value 6. True residual is zero, a global rank-one operator (singular value 3.5), one gated rank-one operator, two overlapping gated operators (singular values 3.5 and 3), or a rare gate (threshold 1.15, prevalence about 12.5%). Orientations and gates are randomly generated and hidden except for the oracle comparator.

For current prediction m(z), form the centered cross-moment M=sum_i (z_i-zbar)(vec(G_i-m(z_i))-rbar)^T. The leading two eigenvectors of M M^T supply candidate gate directions; add six random directions, compared with eight random directions in the control. Threshold candidates 0,+/-1.15 are supplied. Choose one gate by training squared error, restrict each added map to rank one, adjust the global intercept, and repeat once. This is greedy additive overlapping gate discovery, not a fully refitted or general Hasse graph. Candidate rank-one projection uses power iteration. Selection chooses a zero-, one- or two-gate path endpoint by validation MSE plus .15 * parameter proxy/(n*D). Proxy: 36 for a global map, 18 additional per gate, 252 for linear ridge. This overcounts one gate orientation degree of freedom, and is not MDL. Confirmed uses an independent paired context-level mean gain versus global, requiring gain > 1.7 standard errors; exploratory heuristic, not a calibrated significance guarantee. Tests never select. Oracle sees both true directions, not coefficients. Ridge baseline fixed regularization .1; stronger reduced-rank nonlinear baselines remain necessary.

## Results

Mean clean held-out RMSE, 120 training contexts, independent rank-one nuisance:

| Truth | Global | Linear ridge | Random gates | Learned gates | Confirmed | Oracle directions |
|---|---:|---:|---:|---:|---:|---:|
| Null | .234 | .554 | .234 | .245 | .234 | .237 |
| Global | .234 | .574 | .234 | .245 | .234 | .237 |
| Conditional | .756 | .715 | .630 | .490 | .533 | .266 |
| Overlap | .980 | .814 | .862 | .661 | .674 | .318 |
| Rare | .523 | .671 | .497 | .459 | .486 | .273 |

At 48 contexts under rank-one nuisance, learned gate RMSE .671/.915/.579 for conditional/overlap/rare; confirmed .705/.961/.582. Under iid noise with 120 training contexts, learned .382/.569/.321, ridge .468/.606/.413, confirmed .382/.569/.397. At 48 iid contexts ridge beats learned on overlap (.654 vs .683).

Null and global rank-one nuisance cases at 120 contexts: unconfirmed learned method averages .125 gates, confirmed zero gates; at 48 both choose zero gates. Rare iid at 48: learned .75 gates, confirmed .0625 gates and error increases from .403 to .466. Rare rank-one at 120: learned .875 gates, confirmed .3125 gates. Whole-context mean-gain confirmation protects against false structural edits but discards real rare corrections. Global estimator still learns a noisy dense correction even under null; the absence of gates does not imply perfect indifference.

## Interpretation and limitations

A cross-moment of context features and residuals can propose continuous applicability directions without a supplied true predicate. It helps in this deliberately matched model family and with strong phase-specific low-rank nuisance. Oracle gap substantial: learned directions and greedy fitting are far from optimal. The confirmation method should not be adopted unchanged. Need separate evidence for benefit within affected contexts and non-harm elsewhere, with correction for discovery/selection and small subgroup sizes; preserve compact conditional evidence across wake phases. The present experiment is not an end-to-end neural model, does not integrate temporal memory, and uses synthetic residual-map estimates and supplied threshold/rank families. Larger initially planned benchmark exceeded runtime, so this smaller pilot was executed instead; no results from the larger run are used.

Next: validate gate increments independently and retain sufficient statistics of evidence in and out of each proposed domain, compare conditional confirmation to global confirmation at matched null false-edit rates, and allow competing gates to coexist or be revised using functional equivalence. Jointly refit overlapping corrections and include robust low-rank continuous regression/learned nonlinear baselines. Test on independent seeds and real data.
