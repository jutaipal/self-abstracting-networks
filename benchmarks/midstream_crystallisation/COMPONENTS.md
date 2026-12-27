# Can a model reject the wrong parts of a useful prior?

27 December 2026 · Follow-up to the [midstream pilot](README.md)

**Partly.** Checking the prediction change against separate observations reduced copying of false interactions. Scaling the entire update explained most of the gain. The remaining benefit from checking individual rows and columns was small. Neither separate scaling of the leading pattern nor sustained sparsity preserved sensitivity reliably.

## Replication on 32 fresh worlds

Mean clean test RMSE at step 316, weak effect of 0.5. Lower is better. The first three columns describe the same target with the weak interaction present. The last column comes from a paired run with the interaction removed. Source-only pairs are the misleading parts of the related example.

| Method | True interaction | Source-only pairs | All pairs | All pairs, null |
|---|---:|---:|---:|---:|
| Continue unchanged | .589 | .267 | .290 | .270 |
| Residual SVD | .523 | .327 | .323 | .305 |
| Original temporary pull | .413 | .486 | .291 | .306 |
| Strict whole-template decision | .507 | .369 | .288 | .271 |
| Fit one scale on confirmation pairs | .440 | .356 | .278 | .267 |
| Uniform update of matched size | .443 | .343 | .277 | .268 |
| Check rows and columns | .443 | .331 | .276 | .266 |

- Against the original pull, the row and column checks reduced source-only RMSE by .155 in the mean (paired bootstrap interval −.199 to −.112 for the change, 30/32 wins). They raised true-interaction error by .031 (+.005 to +.056). On target-only pairs the error also increased, from .482 to .513. The method still copies some false edges and misses some correct ones.
- Against uniform scaling matched to the size of the local update, the mean source-only advantage fell to .012 (change −.025 to −.0005, 16 wins and 2 ties). The difference in true-interaction RMSE was .00025 (−.0031 to +.0040). The initial 24-world screen found a similar source-only difference of −.018 (−.042 to +.0003). The effect is small and heterogeneous. The matched control inherits the size of the local update, so it isolates placement of attenuation.
- Fitting the leading singular component and the rest separately before local checks gave .445 on true interactions and .336 on source-only pairs. Shuffled templates with that procedure yielded .589 on true interactions. With strong effects, ordinary local checks also cost sensitivity (.560 to .630 versus original pull). On permuted labels, ordinary local checks gave overall RMSE 2.778 versus 2.780 for the unchanged network. The permutation destroys correlations and only serves as a gross diagnostic.

## A misleading early result

A final 32 new worlds compared identical trajectories with and without soft thresholding of the added factors after release. The penalty was fixed at .025 and applied every step. Coordinates could regrow through gradient updates.

| Weak signal, original decision rule | True at 316 | True at 1000 | Source-only at 316 | Source-only at 1000 | Overall at 1000 |
|---|---:|---:|---:|---:|---:|
| Temporary pull | .398 | .438 | .429 | .341 | .328 |
| Pull then soft threshold | .404 | .543 | .318 | .215 | .280 |
| Continue unchanged | .577 | .570 | .222 | .219 | .284 |

At 316 the threshold reduced source-only error in 29/31 informative worlds with little average cost on true interactions. At 1000 most weak recovery was lost, even as overall RMSE looked better than the unchanged baseline. Combining thresholding with local checks also gave worse late recovery (.544 versus .497 without thresholding). I would keep a long checkpoint and score both missing and incorrectly transferred edges whenever testing an intervention. The cheaper first comparator is a single confidence weight on the network change. A useful next test is to choose the weight from evidence for the rare pattern itself and compare against the same weight trained on average error.

## Protocol

- [Screen](components/) used seeds 74101–74124. [Replication and separate scaling](separated/) used 75101–75132. [Soft thresholding](shrinkage/) used 76101–76132. Conditions within a seed share splits and latent variables. Each stage was designed after inspecting the previous one. Checkpoints within a world are repeated measures. No test score enters a fitted prediction.
- Same 32 by 32 synthetic problem and related source library as the earlier pilot. The target receives 512 training pairs, 192 independent confirmation cells and 320 unseen evaluation pairs. Row and column identities recur across splits. A related source shares six of seven positions on each axis by construction. Results measure interpolation with unusually informative prior knowledge. The full matrix of inputs is available throughout. Source support and clean target effects enter only scoring.
- At 178, a train-only proposal selects a signed template. An extra factor starts with zero output, receives the temporary pull for 36 updates and then trains freely. The unchanged and exploratory networks continue in parallel. At 214, 316, 562 and 1000, compute their prediction difference D. This costs a second forward trajectory. No confirmation feedback enters gradient updates. All comparisons use the same step budget, with different amounts of computation.
- For global scaling, minimise confirmation squared error for base + aD with a between 0 and 1. For local checks let z = aD and r be confirmation residuals of the base. Each observed cell contributes z(r − z/2) divided by the mean confirmation squared error after scaling. Sum within each row and column separately. Convert a sum s into a multiplier min(1, 1.25 / (1 + 0.25 exp(−s))). Apply both multipliers to z. Zero evidence preserves the global weight. Each checkpoint recomputes these factors from scratch. The same confirmation cells inform scale and both endpoints, so this is a heuristic, with no calibrated posterior or false-discovery guarantee.
- The matched control scales D to the Frobenius norm of the locally adjusted change. The scrambled control permutes row and column weights and restores that norm. The separate-scaling arm decomposes D by SVD, fits bounded coefficients jointly on its top component and remainder, then checks the top component relative to the adjusted base. The original pull uses the earlier confirmation sign rule and falls back to SVD on disagreement. The strict arm instead requires the earlier two-RMS threshold and falls back to base. The raw proposal enters local checks even on sign disagreement.
- [Means](component_means.tsv) average per-world RMSEs. [Contrasts](component_pairs.tsv) report arm minus reference and descriptive, unadjusted 95% paired percentile intervals from 10,000 world resamples. Missing slices have no test pairs and are marked NA. One world in the last stage lacked source-only pairs. Shared means the intersection of source and target supports, novel means target only, and spurious means source only. In the null the same hypothetical supports define the regions.

## Reproduce

Use the original pilot environment. These commands regenerate tracked tables. The checks also require the archived follow-up tables.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python component.py && python separate.py && python shrink.py && python component_summary.py && python check_components.py' > components-run.log 2>&1 &
```

Checks passed for baseline agreement at three original checkpoints, matched update norms, bounded least-squares fit, unchanged predictions on a zero proposal, equality before shrinkage and exact replay with test labels replaced by NaNs for the first seed of each of the 12 stage-condition combinations.
