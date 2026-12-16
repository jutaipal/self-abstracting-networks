# Ick should target supported, compressible contradictions; memory should retain rejected hypotheses

## Research principle
A large prediction error is not sufficient evidence to dismantle a generalisation. Prefer a repeated contradiction that has a compact description or low-dimensional computational support and predicts independent observations. Unstructured high-dimensional residuals should not drive structural edits. Systematic error, including full-rank but simply parameterised calibration, should remain learnable. A high-dimensional but reproducible systematic effect may justify a more expensive model; no hard universal rank cutoff.

Keep evidence against a previously tried generalisation, indexed by its functional equivalence class, so that later noisy samples cannot simply recreate the same mistake. Maintain competing hypotheses, and permit revisiting rejected hypotheses only when new evidence warrants it. Permanent rejection is inappropriate for genuine changes in the environment. Functional equivalence canonicalisation and rule-specific evidence retention are research objectives, not yet implemented for general neural graphs.

## Experiments and reproduction
Node.js, no dependencies:
    
    node experiments/ick_dimension_memory.js
    node experiments/ick_spectral.js > results/ick_spectral.tsv

[Dimension/memory source](../experiments/ick_dimension_memory.js), [1280 dimension rows](../results/ick_dimension.tsv), [9600 memory rows](../results/ick_memory.tsv), [continuous subspace source](../experiments/ick_spectral.js), [1200 spectral rows](../results/ick_spectral.tsv).

### Description complexity
32 seeds, 128 binary contexts, 48 training, 32 independent validation, 48 held-out contexts. Five noisy observations per context. Coherent corruption randomly shifts 32% of contexts by +/-3.2, constant within context; held-out targets are uncorrupted truth. Each candidate partitions contexts with two median-fitted values, or one global value. Supplied dictionary includes single bits, XORs, XOR-AND compositions, 96 random masks and one training-derived lookup mask. Cost proxies: 0/4/7/11 for global/literal/XOR/composition, 128 for arbitrary lookup masks. Soft code selection minimises validation Huber loss + .045*bits/32. This is a fixed heuristic penalty, not literal MDL or a direct rank estimate. No test data used for selection. Complex truth uses one random mask supplied to all unrestricted methods.

Mean held-out RMSE under coherent corruption:
| Method | Null | Systematic shift | Structured | Complex truth |
|---|---:|---:|---:|---:|
| Global only | .039 | .033 | 1.544 | 2.020 |
| Unrestricted train | .084 | .078 | 1.641 | 2.280 |
| Unrestricted context CV | .100 | .092 | .379 | .185 |
| Hard low-dimensional CV | .102 | .091 | .360 | 2.081 |
| Soft code | .052 | .042 | .365 | .442 |

Soft code selects a non-global model in 6/32 null cases vs 32/32 for all other search methods. It selects a high-cost mask in 26/32 complex-corruption cases, but is worse than unrestricted CV on that complex task. Low-dimensional restriction alone does not prevent false fractures; explicit complexity costs matter. Global-only is best in the null/systematic conditions but fails on structured truth.

### Continuous dimensionality
24 seeds x two labelled sample sizes (64,512) x five tasks x five methods. Original map is identity on 16 dimensions; residual target is zero, negative rank-2/4 orthogonal projector, -.55 identity, or dense random linear matrix. Twenty percent of observations receive independent isotropic noise of SD 2.5 in addition to SD .25 Gaussian noise. Candidates fit residual ridge regression, extract eigenvectors of symmetric part, propose rank-specific suppression/reversal/free scaling, scalar calibration, or general dense correction. Validation uses per-coordinate Huber loss on 128 independent samples; complexity penalty .6*parameter-cost/(n*16). Rank cost is a Grassmann dimension proxy, not a measured description length. Analytic test error is Frobenius norm/sqrt(16). The negative projector family is intentionally favourable to the proposed structural moves.

Mean per-coordinate RMSE, n=512:
| Method | Null | Rank 2 | Rank 4 | Scalar calibration | Dense truth |
|---|---:|---:|---:|---:|---:|
| Dense regression | .133 | .180 | .189 | .191 | .196 |
| Rank<=4 CV | 0 | .069 | .088 | .485 | .545 |
| All CV | .006 | .069 | .088 | .011 | .196 |
| Complexity | .001 | .069 | .088 | .011 | .196 |

Complexity selects no correction in 24/24 null runs at n=64 and 22/24 at n=512. At n=64 it underfits dense truth (.607 versus .431 dense regression); at n=512 it selects dense in all 24 runs. A full-rank scalar correction can have one parameter. Thus distinguish effective dimension of a change from the description length of the operator that produces it.

### Hypothesis memory
32 seeds, 30 phases, eight randomly sampled contexts and two noisy observations per context/phase, 18% independent contamination. Stationary ground truth or alternating between two structured rules at phases 10 and 20 (zero-indexed). Fixed candidate dictionary contains true hypotheses; no neural parameter updates. The per-candidate evidence ledger is a discounted cumulative Huber loss relative to the minimum per batch (subtracting the same constant from every hypothesis leaves selection unchanged). Ledger uses discount .78 and switch penalty .10. Compare current batch, inertia only, cumulative with no forgetting, decay without inertia, and ledger. A wrong return is a switch to an already visited hypothesis not equal in predictions to the current truth. Not a claim that the system knows which hypothesis is objectively wrong.

| Method | Stationary wrong fraction | Stationary wrong returns per phase | Changing wrong fraction | Changing wrong returns per phase |
|---|---:|---:|---:|---:|
| Current | .670 | .218 | .740 | .209 |
| Inertia | .177 | .026 | .369 | .061 |
| Cumulative | .034 | 0 | .357 | 0 |
| Decay | .034 | 0 | .186 | .001 |
| Ledger | .032 | 0 | .190 | 0 |

All methods see the same data within each seed. Decay and ledger work similarly; inertia alone helps substantially but is weaker. In the first four phases after true changes, ledger is still wrong on 59% of phases, decay 57%, cumulative 62%, current 79%. Memory introduces lag and cumulative memory is too rigid. The ledger is standard discounted evidence with switching cost, not a new inference principle.

## Next
1. Discover contradiction subspaces from cross-replicated residual gradients, rather than a supplied predicate or projector grammar. Require independent context-level prediction gains before acting; assess uncertainty and cost of discovery.
2. Maintain compact sufficient statistics of evidence for and against competing graph rewrites. Identify equivalent hypotheses by function, not just syntax, and prioritise alternative abstractions that explain unresolved evidence. Do not retain all noisy points.
3. Learn when to discount historical evidence using change-point or context-dependent models, distinguish changed regimes from sampling noise, and preserve supported particulars.
4. Integrate with end-to-end wake/sleep neural models; compare strong ordinary robust regression, structured regularisation and direct model-selection baselines. These pilots are synthetic with predefined candidate families and costs; no general neural superiority has been established.
