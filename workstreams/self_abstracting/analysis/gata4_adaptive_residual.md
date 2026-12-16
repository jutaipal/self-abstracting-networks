# Adaptive residual retention on GATA4 (2026-12-15)

Follow-up to [internal graph rewriting](gata4_internal_rewrite.md). Hypothesis: residuals should themselves be abstracted, and unsupported high-complexity residuals should disappear. High dimensionality is a prior for sampling noise, not proof: a full-rank systematic effect can be simple, and a real high-dimensional effect may deserve representation with adequate support.

## Reproduce

    node experiments/gata4_adaptive_residual.js Gata4_training.txt 6 > results/gata4_adaptive_residual.tsv

Source: [JavaScript](../experiments/gata4_adaptive_residual.js); [all 132 model evaluations](../results/gata4_adaptive_residual.tsv). Input only the processed uPBM file from DNAffinity (Git blob 84f6017c919ab1ef84fd4a226835ca1cbd24731e). The unverified SELEX example is deliberately excluded. Six new seeds, central canonical 4-mer groups held out (65/15/20% groups), 1000 training sequences, two disjoint batches of 500, clean held-out validation and test. Labels standardized using first batch only. First batch trains dense CNN for 12 epochs, second batch trains candidates for 12 epochs. Two paired conditions: unmodified second-batch scores, or independent Gaussian label perturbations (SD 1.5 in standardized label units, fixed per sequence during training). This is an artificial sampling-noise stress test, not independently replicated biological data.

Candidate bank: dense, ranks 1/2/3/5, rank 3 plus 8 or 24 individually stored residual weights (largest magnitude deviations from rank-3 projection of first-wake weights, indices fixed, values jointly trained), plus separately trained direct rank-3 comparator. Extra low-rank primitives are represented here by higher-rank candidates, not by a general recursive graph discovery method. Adaptive methods select within the same rewritten candidate bank using validation MSE + lambda * C / 500, with lambda=0,.5,1.5. C is stored scalar count plus sparse indices at 8 bits per index relative to assumed 16-bit scalar storage. Not an actual MDL or significance test; no family identifier or precision tradeoff included. No post-selection refit and no test-based candidate selection. No direct adaptive rank/sparse family matched control. Different model candidates have different parameter counts and per-update work. Validation-group heterogeneity and small seed count limit conclusions.

## Mean held-out metrics (six seeds)

| Method | Clean params | Clean Pearson | Clean MSE | Noisy params | Noisy Pearson | Noisy MSE |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 209 | .239 | .927 | 209 | .200 | 1.052 |
| Rank 1 | 49 | .242 | .967 | 49 | .190 | 1.077 |
| Rank 3 | 113 | .241 | 1.033 | 113 | .209 | 1.031 |
| Rank 5 | 177 | .256 | .953 | 177 | .225 | 1.087 |
| Rank 3 + 8 sparse | 121 | .255 | .960 | 121 | .191 | 1.056 |
| Rank 3 + 24 sparse | 137 | .241 | .995 | 137 | .216 | 1.029 |
| Direct rank 3 | 113 | .232 | .976 | 113 | .225 | 1.006 |
| Adaptive CV | 109 | .261 | .946 | 91.7 | .195 | 1.114 |
| Adaptive cost (.5) | 49 | .242 | .967 | 70.3 | .190 | 1.067 |
| Adaptive cost (1.5) | 49 | .242 | .967 | 54.3 | .188 | 1.066 |

Clean CV choices: dense, rank5, rank3+sparse8, rank1, rank1, rank1. Noisy CV choices: rank5, rank1, rank1, rank1, rank1, rank5. Moderate penalty selects rank1 in all clean runs, but rank5 in one noisy run: complexity penalty alone does not reliably adapt to noise. Strong penalty selects rank2 in one noisy run, rank1 in the remainder. The sparse residual bank has occasional predictive value, not consistent superiority; no ground-truth residual identities in this biological dataset. Clean CV improves mean correlation but not MSE compared with dense; noisy CV worsens MSE, and direct rank3 achieves the best mean noisy test MSE among reported methods. No demonstrated advantage of the adaptive penalty over matched direct training, and no evidence that the actual high-rank residual of a particular run is necessarily noise.

## Next step

Estimate reproducible functional dimension rather than raw weight rank. Fit independent wake-phase residual-gradient sketches, in aligned/whitened activation coordinates. Use off-diagonal cross-products to estimate stable low-dimensional signal and compare to an empirical null (e.g. independent block permutations respecting sequence/assay structure). Conditional repetition can support rare particulars. Accept an additional residual component only when predictive gain on independent contexts outweighs its code cost and uncertainty; retain sufficient statistics for inconclusive candidate components and do not materialize individual noise states. Stable systematic error or simple full-rank calibration should survive. A controlled planted signal test on real sequence features should distinguish support for true complex rules from rejection of high-dimensional noise. Need true independent assay replicates and a direct matched adaptive model baseline before claiming predictive benefit.
