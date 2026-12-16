# IID generalization counterexamples: feature evidence versus prediction-loss climbing

2026-12-16. Unlike the earlier feature-fog shift experiment, **every training, validation and test observation here comes from exactly the same generator**. No nuisance correlation is removed at test time. There are two distinct mechanisms: noisy global selection in a heteroskedastic sample, and a genuine local optimum in the population loss over a correlated feature dictionary.

## Reproduce

    node experiments/shard_iid_fog.js 16 > results/shard_iid_fog.tsv
    node experiments/shard_iid_fog_stress.js 12 > results/shard_iid_fog_stress.tsv
    node experiments/shard_iid_proxy_trap.js 48 > results/shard_iid_proxy_trap.tsv

All dependency-free Node.js. 576 + 840 + 480 = 1896 method/seed/task evaluations. All raw per-seed results committed. Actual raw random observations are generated and sufficient statistics accumulated, not coefficient observations simulated independently. Test samples are not used for fitting or selecting models. Analytic expected excess squared error is computed from the known covariance and true coefficients, only for evaluation. Independent test latent-function MSE and noisy-label MSE also reported. No claims about real biology, neural network superiority, or general causal discovery.

## Example A: global selection of noise over rare genuine mechanisms

There are nine disjoint observed context groups: common probability .75, eight rare groups each .25/8. A feature is available only in its group; this is a supplied hard categorical gate, not learned OR logic. The common group has 80 candidate columns (4 genuine), each rare group 12 (3 genuine). Each active raw input is an independent random sign times a shared uniform dose in [.5,1.5]. Across ranks 1..28, true signed coefficients have magnitude 2.4*j^(-.65). Remaining 148 coefficients zero. y = x^T beta + Gaussian observation noise. Heteroskedastic scenario SD 4 common, .3 rare; homoskedastic control SD 1 everywhere. Context probabilities, feature law, coefficients and noise are identical in all streams. 2048 independent discovery, 2048 independent validation, 8192 independent test observations per seed; 16 seeds. No intercept by construction. Exact expected excess MSE = sum_g p_g*(13/12)*||estimated_beta_g-beta_g||^2. Expected noisy MSE adds sum_g p_g*sigma_g^2. Test empirical latent-function and noisy-label MSE use actual independent raw observations.

All methods have the same dictionary and context information. Feature detector computes partial coefficient contrasts from full OLS in each group (provisional regression estimates, not yet the final predictive model), using supplied group noise SD and inverse Gram diagonals. Require abs discovery z >3.5, same signed independent validation z >2.5, then lock the support and jointly refit coefficients on pooled discovery+validation. This is replicated statistical selection; not an uncalibrated claim that magnitude alone implies causal identity. In this model the true noise variances and independent streams allow a simple per-candidate Gaussian null interpretation; thresholds are not adaptively tuned. The conditional model class is supplied, not learned.

Global forward stepwise chooses the exact greatest training SSE reduction among all one-feature additions, jointly refitting selected coefficients, up to 80 steps. Global CV chooses prefix by validation SSE, global_28 uses true cardinality as a budget, global_matched uses feature-evidence cardinality. Final refit on pooled samples. Weighted versions use inverse noise variance to rank changes AND score validation. L1 coordinate descent, either column-normalized or raw penalty, path selected by same validation objective; pooled refit using sqrt(2) times selected penalty (approximate sample-size adjustment); relaxed L1 fixed support OLS also included. Ridge selects from fixed grid by validation, then pooled refit with selected penalty. Numerical solvers/regularization grids not globally certified; forward selection is local and not exhaustive best-subset selection. All OLS unrestricted baseline.

Heteroskedastic, means across 16 seeds:
| Method | True/28 | False | Exact excess MSE | Independent noisy test MSE |
|---|---:|---:|---:|---:|
| Global top28 | 9.188 | 18.813 | .247260 | 12.345345 |
| Global CV | 4 | .125 | .193880 | 12.280951 |
| Global L1 standardized | 10.625 | 9.125 | .225254 | 12.307267 |
| Global ridge | 28 | 148 | .302959 | 12.392125 |
| All OLS | 28 | 148 | .299596 | 12.389821 |
| Feature evidence | 28 | 0 | .014970 | 12.102896 |
| Weighted global CV | 28 | .125 | .014982 | 12.102903 |

Empirical noise-only MSE 12.086852. Feature evidence beats ordinary global CV in all 16 seeds on exact excess, empirical latent-function MSE, and independent noisy-label MSE. Paired noisy-MSE improvement .178055 (SD .014356). Relative improvement in **total** noisy-label MSE ~1.45%, not 13x; excess MSE ratio ~12.95. Same budget top28 has LOWER pooled training noisy MSE than feature model (11.891403 vs 11.928737), but much worse IID test risk. Ordinary CV stops at four common mechanisms rather than climbing through noisy additions to reach rare mechanisms. Weighted global CV matches feature-aware detection and prediction: the mechanism is accounting for differing information per observation, not a universal failure of prediction objectives.

Homoskedastic negative control: global CV excess .028123, standardized L1 .025882, feature evidence .085577 (11.188 true, zero false). Conservative feature thresholds can underfit and lose prediction performance. The distinction between statistical support and decision-optimal shrinkage matters.

### Stress test: unknown variances and weaker noise ratios

12 fresh seeds per condition, same 2048+2048 observations, 4096 test, rare SD .3, common-to-rare SD ratios 2,4,8,13; homogeneous SD1 control. Group noise SD estimated from discovery full-model OLS residual SSE divided by n_g-d_g. No extra data. Feature estimate uses these instead of true SD; global weighted estimate uses them for training and validation. Loose detector thresholds 2 and 1.5 included. Also group-specific validation-tuned standardized L1 paths (separate lambda per context) and relaxed support refits, same data. All methods use supplied grouping. Neither noise estimation nor validation threshold is oracle in estimated methods.

| Common/rare SD ratio | Global CV excess | Feature estimated excess | Weighted estimated CV excess |
|---|---:|---:|---:|
| 2 | .001076 | .000814 | .000814 |
| 4 | .015573 | .001457 | .001457 |
| 8 | .109704 | .004031 | .004031 |
| 13 | .194203 | .009662 | .009662 |

All estimated feature and estimated weighted CV models at those ratios recover all 28 true and no false on average (indeed all seeds). At ratio13 group L1 excess .097927 and refit .111338; global CV finds 4.583 true, 1.167 false. Feature estimated beats global CV on noisy test in all 12 seeds (mean improvement .176211, SD .023788). Homogeneous: feature estimated .077789, loose .034345, global CV .030395 and standardized L1 .027255. This reinforces the important negative control. Need other designs to establish improvement over appropriately specified global optimization.

## Example B: an exact population-loss trap, with no heteroskedasticity

This is a minimal clear example of why representation climbing using single edits can fail even with unlimited data.

Take independent unit-variance centered A,B,U,V (Gaussian in simulation); target f=A+B. Four available candidate features:
    X1 = A
    X2 = B
    X3 = A+B+0.65 U
    X4 = A+B-0.65 U+0.30 V

Limit the representation to two features. For each subset, optimize its linear weights exactly in population. The resulting excess risks (unit effect/dose, no observation noise term):
| Subset | Exact MSE |
|---|---:|
| X1,X2 | 0 |
| X1,X3 | .2970123023 |
| X2,X3 | .2970123023 |
| X1,X4 | .3388429752 |
| X2,X4 | .3388429752 |
| X3,X4 | .0211365958 |

The best single feature is X3 (single-feature risk 2*.65^2/(2+.65^2) ~ .349); then X4 is the best second addition. X3/X4 nearly cancel nuisance U. Any one-feature swap to a true variable worsens loss by >.275, but replacing both with X1/X2 removes all approximation error. Thus X3,X4 is a strict one-swap local minimum with an arbitrarily clear global optimum. This is not failure of an exact global minimizer; the exhaustive pair search solves it. The full joint model is identifiable because X1,X2,X3,X4 are linearly independent when both nuisance scales are nonzero. Partial conditional contrasts give exactly zero population coefficients for X3 and X4; they can identify the true pair without a greedy predictive path. In observational data, stable proxies that are perfectly collinear with truth would not be distinguishable.

### Raw IID extension with long-tailed contexts

12 groups with p_g proportional to g^-0.8, beta_g=1.7*g^-0.65, same four raw features per group (fresh A,B,U,V per sample), multiplied by uniform dose [.5,1.5]. Target latent beta_g*(X1+X2), observed with **common** Gaussian noise SD .12. Supplied categorical gate for group. Fixed two-feature budget per group (24 total) for greedy and exhaustive; feature detector at most two per group. 48 seeds, n=2048 or 8192 discovery and independent validation each; 8192 independent test. All streams same distribution, no change in proxy correlations. Greedy first chooses best single by training loss, then best addition, then iterates any one-swap improvement using validation or training loss. Each support receives jointly optimized weights for every comparison; final weights pooled. Exhaustive pair evaluates all six pair models on validation. Feature partial OLS tests discovery abs z>3, confirmation same sign z>2; if >2 candidates keep largest partial z, if <2 keep fewer. Full OLS includes all four per group. This is a supplied dictionary and small structural search, not neural feature learning.

| n per train stream | Method | Genuine/24 | Proxy features | Exact groups/12 | Expected excess MSE | Noisy IID test MSE |
|---:|---|---:|---:|---:|---:|---:|
|2048|Greedy+swap|0|24|0|.0260251|.0404620|
|2048|Feature evidence|22.333|0|11.083|.0091602|.0234960|
|2048|Exhaustive pairs|23.542|.458|11.771|.0001057|.0144678|
|2048|Full OLS|24|24|0|.0001699|.0145288|
|8192|Greedy+swap|0|24|0|.0259008|.0402580|
|8192|Feature evidence|24|0|12|.0000212|.0143994|
|8192|Exhaustive pairs|24|0|12|.0000212|.0143994|
|8192|Full OLS|24|24|0|.0000425|.0144175|

At n=8192 feature evidence escapes the trap in all 48 seeds and exactly matches exhaustive pairs. It improves noisy test MSE in all 48 (paired mean .0258585, SD .0007723); excess MSE ratio ~1220 using unrounded values. The greedy model remains trapped with increasing data because it is optimizing only one-edit changes. At n=2048, feature tests are too conservative on some rare groups; exhaustive and full OLS outperform it substantially. Full OLS does not recover sparse identity, but predicts very well. No claim that feature evidence always beats global fitting. This toy intentionally constructs a stable proxy pair and a structural constraint; extending to unknown nonlinear features, larger candidate spaces and competing generalizations is the open task.

## Interpretation

Two different issues can obstruct loss-driven structural learning even in IID samples: finite-sample allocation of a shared representation budget under uneven noise, and nonconvexity of the structure search. Neither proves that exact minimization of the true population loss could fail at prediction on its own distribution. The second example illustrates a coordinated Hasse-space jump; feature-level conditional tests can propose the jump without accepting each bad intermediate model. The first illustrates unequal opportunity/information and the need for feature-specific evidence. A proper next comparison should allow equally rich discovery primitives, test actual nonlinear learners, robust likelihood/heteroskedastic training, regularization and multi-edit optimizers, and account for feature-search cost. Maintain feature-specific support separately from weights, especially dormant gates; avoid treating missing support as negative evidence. See earlier [feature fog](shard_feature_fog.md) for context-shift and Boolean gate experiments.

Code commits: c942f0c (IID fog), bed2b46 (estimated noise controls), eaa0721 (exact population trap + IID samples).
