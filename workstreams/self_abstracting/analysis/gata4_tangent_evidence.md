# Evidence for residual structure in a frozen GATA4 CNN (2026-12-15)

Follow-up to [adaptive residuals](gata4_adaptive_residual.md). Hypothesis: the normal-space component of independently estimated residual gradients can reveal new computational primitives without fitting a separate dense network to every wake batch.

## Reproduction

Node.js, no dependencies. Use the same public processed uPBM file Gata4_training.txt (DNAffinity Git blob 84f6017c919ab1ef84fd4a226835ca1cbd24731e). No unverified SELEX example used.

    node experiments/gata4_tangent_evidence.js Gata4_training.txt 8 > results/gata4_tangent_evidence.tsv
    node experiments/gata4_preconditioned_evidence.js Gata4_training.txt 6 > results/gata4_preconditioned_evidence.tsv

400 + 444 evaluations, seeds 20–27 and 28–33. Reverse-complement-grouped 10-mers randomly split: 500 initial training, 600 discovery (4 batches x 150), 240 validation (4 x 60), 360 confirmation (6 x 60), 1200 untouched test. These are random disjoint sequence groups, not family holdouts, independent assays or biological replicates. Scores standardized using initial batch. CNN 8 width-six filters, strand-symmetric max pooling/ReLU, dense 12 epochs, rank-three rewrite and 4 epochs on initial samples. Freeze base after this. Compute output Jacobian of filter weights, project onto normal space of rank-three matrix manifold: P_Uperp J P_Vperp, where U,V are spans of existing factors. Scale by discovery RMS Jacobian norm. This allows proposals to explore new primitive directions but excludes adaptation within the old rank-three tangent, biases and readout. A linearized residual prediction is delta f = <J_normal,W>/rms. This is not a full end-to-end wake/sleep network.

Five tasks: null (exact frozen prediction is truth), planted rank-one normal-space perturbation, projected single-coordinate perturbation (sparse description, not necessarily sparse actual weight matrix), real unmodified PBM targets and real PBM with artificial corruption. Planted truth defined in the linearized function, scaled to .65 discovery RMS. Noisy tasks add an independently oriented, normal-space rank-one nuisance each batch with discovery RMS 1.3, plus independent Gaussian .7 SD per sequence. Discovery, validation and confirmation have independently drawn nuisance maps. Test targets exclude added nuisance. This is an artificial stress test, not naturally measured assay noise. Planted and nuisance distributions are deliberately matched to the proposal family; true operators not supplied to learner. Only sparse coordinate indices are candidates.

Pooled gradient covariance uses (sum G_i)(sum G_i)^T and its right-space analogue. Cross uses off-diagonal products, subtracting sum G_i G_i^T. Build ranks 1–3 of left/right eigenspaces (up to k^2 core coefficients), fit core by ridge in pooled feature covariance. Random bases, sparse top absolute gradient coordinates (1,4,12), full ridge and zero baseline. Second experiment also uses preconditioned per-batch G_i=(A+.03I)^-1 g_i, where A is pooled discovery feature covariance; approximate conjugate gradients. This removes part of the shared activation anisotropy, but finite-sample error and batch-specific covariance remain. Off-diagonal estimator is not guaranteed unbiased for true parameter covariance. Select rank and ridge penalty by validation loss; adaptive uses .001 times approximate scalar cost (k*(8+24)+k^2, sparse 1.5k, full ridge 192). Cost is proxy, not actual description length; projected features can be reconstructed from base, but sketches and candidate memory are not included. Candidate banks share discovery and validation. Confirmation tests mean incremental squared-error benefit versus frozen base across six new batches, requiring >1.5 standard errors. Heuristic, not calibrated for selection, and no claim of guaranteed type-I error control. No refit on confirmation or test. Dense ridge is linear correction, not full network fine-tuning. Current code retains Jacobians for the benchmark rather than streaming sketches.

An initial run had a variable-shadowing bug in the rank cost (D was a batch array inside the loop); its commit 097783d is superseded by corrected rerun 87e72dc. All reported numbers use the corrected data. Both new runs verify finite cost and test MSE.

## Eight-seed linearized pilot (test MSE)

| Method | Null | Planted rank1 | Planted particular | Real clean | Real noisy |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0 | .438 | .432 | .725 | .725 |
| Pooled | .033 | .408 | .430 | .715 | .729 |
| Cross | .016 | .402 | .392 | .715 | .727 |
| Random | .005 | .395 | .399 | .722 | .729 |
| Sparse | .026 | .349 | .355 | .715 | .746 |
| Ridge | .006 | .306 | .402 | .707 | .729 |
| Adaptive cost | .026 | .349 | .374 | .721 | .746 |
| Adaptive confirmed | 0 | .358 | .374 | .722 | .727 |

Confirmed pooled, cross and adaptive reject all null edits (8/8 each). Unconfirmed adaptive accepts 2/8 null, 8/8 rank1, 6/8 sparse. Confirmed adaptive accepts 0/8 null, 5/8 rank1, 2/8 sparse. Confirmed cross rejects all real-noisy edits but also all planted-sparse edits. Confirmation is too conservative for genuine rare/weak signal. Small number of seeds; no universal false positive claim.

## Preconditioned six-seed follow-up (test MSE, linearized)

| Method | Null | Rank1 | Particular | Real clean | Real noisy |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0 | .400 | .462 | .749 | .749 |
| Pooled | .018 | .305 | .341 | .743 | .763 |
| Cross | .029 | .282 | .373 | .747 | .750 |
| Preconditioned pooled | .004 | .260 | .277 | .745 | .751 |
| Preconditioned cross | .004 | .253 | .303 | .744 | .750 |
| Sparse | .023 | .329 | .286 | .745 | .769 |
| Ridge | .005 | .316 | .326 | .742 | .752 |
| Adaptive cost | .023 | .270 | .279 | .749 | .769 |
| Adaptive confirmed | 0 | .363 | .449 | .751 | .749 |

Preconditioned cross reduces planted rank1 MSE by 37% vs frozen base and 10% vs ordinary cross in this pilot; preconditioned pooled is nearly as good. Preconditioned cross confirmed accepts 2/6 rank1, 2/6 sparse and 0/6 null. No superiority on real unmodified or corrupted data. Mean values are within-pilot paired averages; different seeds/splits, not an independent biological replication.

## Actual nonlinear deployment

In follow-up also apply projected correction to original filters W + P(W_delta)/rms and compute exact nonlinear network predictions. A good tangent-space fit does not ensure a good nonlinear correction: max-pool winner and ReLU state can change. Planted labels are defined by linearized truth, so mismatch on planted tasks is a stress test of approximation, not a proof of failure to recover a realizable nonlinear network. In rank1 planted control, preconditioned cross linear MSE .253 but nonlinear MSE .456, worse than frozen .400. In real clean, preconditioned cross actual MSE .741 vs frozen .749, a small improvement. Select actual nonlinear validation MSE plus cost from all candidates (including full ridge), yielding clean/noisy actual MSE .742/.754, mean added cost proxy 2.75/2.5. Independent nonlinear confirmation rejects every selected correction in both real tasks (6/6), yielding .749 in both. The test data do not select candidates. No claim of deployed compressed representation: nonlinear evaluation reconstructs full weights; storage is a proposed factor/sparse delta code.

## Research implications

1. Evidence-based indifference works on nulls but simplistic confirmation rejects too many genuine features. Retain provisional low-dimensional candidate statistics rather than delete after one failed test. Run sequential independent evidence accumulation with pre-specified error budgets; compare pooling all evidence, fixed-window forgetting and change detection at equal false-edit rates.
2. Use activation metric (or approximate Gauss–Newton) in the discovery procedure. Correlated features can rotate gradient directions away from the underlying computational direction. Preconditioning was useful on planted controls, not sufficient for real prediction.
3. Structural proposals should be tested as actual graph edits. Optimize a small reversible step along an atom, recompute Jacobian after activation changes, and evaluate on independent contexts. Include exact expansion with a residual path, and re-abstract that residual instead of forcing collapse. Compare directly trained rank/sparse models, ordinary full-network adaptation and replay with matched budgets.
4. This experiment evaluates a restricted candidate bank, not a recursive autonomous abstraction system. Does not test genuine high-dimensional truth or simple full-rank systematic effects; add those controls before asserting dimensionality distinguishes signal/noise. Future real-data test needs independent verified assays, family splits and stronger biological models.
