# Cross-replicated aversion: independently discover stable contradiction subspaces

2026-12-15. Follow-up to [dimension and memory](ick_dimension_memory.md).

## Hypothesis

Low rank within one wake context is insufficient: transient rank-one nuisance can be simpler and stronger than persistent signal. For local estimates G_i = S + E_i, independent zero-mean E_i imply E[G_i G_j^T] = SS^T for i != j. Estimate both left and right covariance by off-diagonal cross-products and select eigenvectors, then fit a joint residual correction within the proposed subspaces. This is a noise-bias correction, not a proof of novel inference or optimality. Local ridge estimates are themselves biased; the ideal identity is conditional on the additive model. Finite-sample cross matrices can be indefinite.

## Benchmark

[Source](../experiments/ick_cross_replicated.py). NumPy only. From repository root:

    OPENBLAS_NUM_THREADS=1 python experiments/ick_cross_replicated.py > results/ick_cross_replicated.tsv

32 seeds, dimension 24, 3 training schedules (4x48, 12x48, 4x192), two independent validation environments with the same per-environment sample size as training, 5 truth families, 3 nuisance models, 7 methods: 10,080 rows. Truth is zero, a random rank-three map (singular values 2.5, 2, 1.5), scalar calibration -.55 I, both rank-three and calibration, or dense random map. All observations have iid output noise SD .5. Context-dense adds an independent random map with entry SD 1.1/sqrt(24); context-rank1 adds a new independently oriented rank-one map with singular value 6 in each environment. Evaluation is analytic clean prediction RMSE for isotropic inputs, ||M-S||_F/sqrt(24); truth not used in candidate fitting or selection.

Compare CV ridge (including zero), direct pooled ridge SVD, SVD of averaged local ridge maps, and off-diagonal cross covariance eigenspaces of the same local maps. All subspace methods share zero, scalar, dense ridge and rank/optional scalar candidates, with CV alone or CV + .5*parameter-count/(n*k*24). Rank grid and model families are supplied, orientations are not. Parameter count is not actual MDL. Penalty and noise conditions are exploratory fixed choices. This benchmark uses data during candidate fitting and validation, not fully autonomous offline sleep.

## Results (mean analytic clean prediction RMSE, 4x48)

| Noise | Truth | Ridge CV | Direct cost | Pooled cost | Cross cost | Cross CV |
|---|---|---:|---:|---:|---:|---:|
| IID | None | .001 | .000 | .000 | .000 | .003 |
| IID | Rank3 | .185 | .093 | .114 | .116 | .116 |
| IID | Scalar | .179 | .006 | .006 | .006 | .006 |
| IID | Mixed | .188 | .094 | .115 | .117 | .117 |
| IID | Dense | .176 | .182 | .176 | .176 | .176 |
| Context dense | None | .012 | .008 | .008 | .008 | .021 |
| Context dense | Rank3 | .499 | .353 | .304 | .305 | .305 |
| Context dense | Scalar | .443 | .027 | .027 | .027 | .027 |
| Context dense | Mixed | .579 | .355 | .306 | .307 | .307 |
| Context dense | Dense | .390 | .436 | .437 | .438 | .390 |
| Context rank1 | None | .009 | .008 | .008 | .013 | .023 |
| Context rank1 | Rank3 | .522 | .533 | .512 | .339 | .337 |
| Context rank1 | Scalar | .460 | .023 | .023 | .028 | .028 |
| Context rank1 | Mixed | .593 | .596 | .521 | .341 | .339 |
| Context rank1 | Dense | .395 | .438 | .438 | .448 | .398 |

Rank-one nuisance, true rank-three signal:
| n | k | Ridge CV | Direct cost | Pooled cost | Cross cost |
|---:|---:|---:|---:|---:|---:|
| 48 | 4 | .522 | .533 | .512 | .339 |
| 48 | 12 | .409 | .246 | .203 | .188 |
| 192 | 4 | .490 | .492 | .478 | .317 |

Paired 4x48 rank-one nuisance / rank-three truth: cross cost minus pooled cost mean -.17356 (SE .00809), versus direct cost -.19410 (SE .01092); 32/32 paired wins against each. Exploratory, not independent confirmatory evidence. The benefit is specific to phase-varying anisotropic nuisance; for IID noise direct SVD wins and for isotropic context nuisance cross and averaged-local SVD are essentially tied. More context diversity helps more than more samples per context here, with different total sample sizes.

Null control: cross cost chooses a nonzero model in 2/32 IID, 12/32 context-dense, 10/32 context-rank1 runs at 4x48; all but one of these are scalar calibration, and the remaining one is scalar+rank1. With more samples, some false structured corrections remain. Dense truth is underfit by the cost penalty under limited noisy contexts. Neither a rank cutoff nor cross-replication eliminates false edits. Need an independent context-level acceptance gate (including calibration) and explicit supported rare contexts. Stable bias shared across environments is indistinguishable from truth without further evidence; meaningful context-specific signal should be represented as conditional rules rather than rejected.

## Next

Use an independent context-level predictive improvement gate with uncertainty and discovery multiplicity control. Discover applicability contexts for residuals that are reproducible only conditionally. Combine cross-replicated statistics with a discounted functional evidence ledger for competing rewrites and test in a real neural wake/sleep network against equal-family direct and robust baselines. Do not retain all noisy points. The present code retains data and estimates local maps for a controlled pilot; compact streaming sketches and general graph rewrites remain to be implemented.

Full per-seed TSV can be regenerated with the command above; this commit records the source and selected aggregate results, not the raw TSV.
