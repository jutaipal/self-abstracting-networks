# Intermediate dimensionality: residual-orthogonal free capacity beside leashed features

**Date:** 2026-12-24 · Claude Opus 5 (extended thinking), concept-level guidance from J. Taipale.

## Question

Feature-first learning fixes the search dimension at the number of supplied features; end-to-end
learning starts with an ambient dimension that is effectively unbounded. A hybrid with *leashed*
(supplied) features plus a *free* block is an intermediate point, but the free block can absorb the
effects that the leashed features should carry, after which the features receive no gradient and
stop being revised. We call that **collapse**.

The proposal tested here: solve the leashed readout analytically at every step (variable
projection), zero-initialise the free readout, and residualise the free block's contribution
against the leashed design. Two choices of design:

| Setting | Free-block columns enter the readout as |
|---|---|
| `none` | the raw filter outputs `G` |
| `phi` | `G` residualised against `span([1, Phi])` |
| `phi_tan` | `G` residualised against `span([1, Phi, dPhi/dtheta])` |

The tangent `dPhi/dtheta` matters only because the leashed features are themselves revisable: a free
filter orthogonal to the current `Phi` can still sit exactly where a small revision of a supplied PWM
would have gone. Residualisation coefficients are fitted on a **separate unlabelled sequence set**, so
orthogonality has to generalise out of sample rather than hold only on the training rows.

## Design

- 100-bp random sequences; 16 true PWM motifs (width 8, Dirichlet concentration 0.3).
- Long-tailed insertion frequency `0.30 * k^-1.15` (0.300 down to 0.012) and effect size
  `k^-0.55` with random sign (|beta| 1.00 down to 0.218).
- `y = sum_k beta_k * maxpool(logodds_k, x) + N(0, 1)`; `var(f) ~ 9`, so the noise floor is 1.0.
- **12 of the 16 motifs are supplied to the learner as perturbed log-odds matrices**
  (additive Gaussian noise, SD 0.35), so feature revision is necessary and is the thing the free
  block could steal. **4 motifs are withheld** and are the free block's legitimate target.
- Free block: 12 filters of the same PWM/max-pool family, random initialisation, filter norms held
  at the mean leashed norm.
- 8,000 training (2,000 of them held out for ridge selection), 8,000 test, 5,000 separate unlabelled
  sequences for the residualisation coefficients.
- Learner: max-pool subgradient (argmax window) gives exact tangents, so each step is a damped
  Gauss-Newton step on the filter parameters with the readout refitted by ridge
  (lambda selected from {1e-3, 1e-2, 1e-1, 1, 10} on the held-out rows every 10 steps).
  60 steps; the free readout is held at zero for the first 15 (features-first credit ordering).
  For `phi`/`phi_tan` the free-filter gradient includes the derivative of the residualisation
  (the Golub-Pereyra term), not just the derivative of `G`.
- Seeds 0-4. Every configuration is also run with the training response shuffled, as a null.

## Metrics

- **Excess test MSE** = test MSE - 1.0 (the noise variance).
- **Intervention recovery**: for each true motif, 600 matched sequence pairs (motif inserted vs a
  position-shuffled version of the same motif inserted, same background and position). A motif counts
  as recovered when the predicted mean effect is within [0.5, 1.5] of the true mean effect.
- **Leash share** (the collapse metric) = `|d_leash| / (|d_leash| + |d_free|)` for each motif, where
  `d_leash` and `d_free` are that motif's intervention effect carried by the leashed and the free
  block separately. Collapse is a low leash share on a *supplied* motif.
- Effective degrees of freedom of each block, `tr(X_b (X'X + lambda I)^-1 X_b')`.

## Results (mean over 5 seeds)

| setting | excess MSE | supplied recovered /12 | withheld /4 | rarest 6 /6 | leash share, supplied | leash share, withheld | df leash | df free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.367 | 12.0 | 2.6 | 4.6 | 0.953 | 0.347 | 12.00 | 11.99 |
| `phi` | 0.261 | 11.8 | 3.4 | 5.4 | 0.899 | 0.254 | 12.00 | 11.99 |
| `phi_tan` | 0.268 | 12.0 | 3.4 | 5.4 | 0.958 | 0.265 | 12.00 | 12.00 |

Paired per-seed differences against `none`:

- excess MSE: `phi` -0.106 (SE 0.043, better on 4/5 seeds); `phi_tan` -0.099 (SE 0.050, 4/5).
  `phi_tan - phi` = +0.007 (SE 0.028) — the two projections predict equally well.
- withheld recovery and rarest-6 recovery: both +0.8 motifs (SE 0.490 and 0.374).
- leash share on supplied motifs: `phi` **-0.054 (SE 0.027, worse on 5/5 seeds)**;
  `phi_tan` +0.005 (SE 0.009). `phi_tan - phi` = **+0.059 (SE 0.022)**.

**Null controls** (training response shuffled): excess MSE 13.3-13.5 and 0/16 motifs recovered in
every setting, so no part of the recovery is manufactured by the projection machinery.

## Interpretation

1. Residualising the free block improves prediction and rare-mechanism recovery, and both variants
   do so by the same amount. The prediction gain comes from residualisation itself.
2. **Projecting against the feature span alone measurably steals credit from the features**
   (leash share 0.953 -> 0.899, worse on every seed). Adding the feature tangent restores it (0.958)
   at no cost in prediction. This is the predicted mechanism and is the main result here.
3. Collapse was mild in this generator to begin with: with no projection at all the leashed block
   still carried 95.3% of the supplied motifs' effects. The features-first warm start plus the
   zero-initialised free readout appear to be doing most of that work, so this experiment does not
   establish that the projection is what prevents a takeover — only that `phi` alone degrades credit
   assignment and `phi + tangent` does not.

## Limitations

- Five seeds; the differences in recovery counts are within about one SE.
- The free block is in the same PWM/max-pool family as the leashed features, which is the most
  favourable case for confusion but not the realistic one.
- No CNN or end-to-end control, no training-size sweep, no real expression data.
- The out-of-family component is modelled only as withheld motifs of the same family; genuine
  out-of-family structure (interactions, positional effects, site multiplicity) is not tested.
- Single architecture, single noise level, single perturbation size for the supplied features.

## Reproduce

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python projection_test.py

Writes `projection_summary.csv` (one row per seed x setting x null) and `projection_motifs.csv`
(one row per motif, with its true, leashed and free intervention effects). About 12 minutes on two
CPU cores. Python 3.13.18, NumPy 2.5.3, pandas 3.0.5. All randomness is seeded from the loop seed;
rerunning with the same seed reproduces the stored tables.

---

# Ablation: remove the features-first credit ordering (negative result)

`ablation_no_warm_start.py`, same generator and seeds, `T0 = 0` so the free readout is fitted from
the first step, with 12 and with 24 free filters. **The prediction recorded before running was that
`phi` would lose credit badly and `phi_tan` would hold it, with collapse appearing under `none`. The
collapse did not appear.**

| free filters | setting | excess MSE | supplied /12 | withheld /4 | rarest 6 /6 | leash share, supplied |
|---:|---|---:|---:|---:|---:|---:|
| 12 | `none` | 0.346 | 12.0 | 2.6 | 4.6 | 0.958 |
| 12 | `phi` | 0.345 | 12.0 | 2.6 | 4.6 | 0.905 |
| 12 | `phi_tan` | 0.758 | 12.0 | 3.0 | 5.0 | 0.957 |
| 24 | `none` | 0.297 | 12.0 | 3.6 | 5.6 | 0.946 |
| 24 | `phi` | 0.313 | 12.0 | 3.4 | 5.4 | 0.877 |
| 24 | `phi_tan` | 0.344 | 12.0 | 3.2 | 5.2 | 0.953 |

## What this changes

1. **There is no collapse in this generator, with or without the warm start.** Without any
   projection and without credit ordering the leashed block still carried 92-97% of the supplied
   motifs' intervention effects on every seed, and giving the free block twice the capacity did not
   change that (0.946). The collapse the whole design was built to detect does not occur here, so
   this benchmark cannot test the remedy. Either the generator is too favourable — strong, clearly
   separated motifs and an analytic leashed solve that claims them first — or collapse needs
   conditions this design does not create (near-duplicate or correlated features, much weaker
   supplied effects, or a free block that can represent the supplied features exactly).
2. **The prediction gain reported above was contingent on the warm start.** With `T0 = 0` the
   advantage of residualisation disappears: 0.346 (`none`) vs 0.345 (`phi`) at 12 free filters, and
   0.297 vs 0.313 at 24. The earlier 0.367 -> 0.261 improvement should therefore be attributed to
   the combination of credit ordering and residualisation, not to residualisation alone.
3. **The one finding that replicates across all four conditions is the credit effect of the tangent
   term.** `phi` lowers the leashed credit share every time (-0.054 SE 0.027 with warm start;
   -0.053 SE 0.016 at 12 free filters and -0.069 SE 0.029 at 24 without), losing on 0/5, 0/5 and 1/5
   seeds respectively, while `phi_tan` is neutral to slightly positive (+0.005, -0.001, +0.006).
   Residualising against the feature span alone reliably moves credit off the features; including
   the feature tangent reliably does not.
4. **`phi_tan` is not free of cost.** The 0.758 mean excess at 12 free filters is one divergent seed
   (seed 1, excess 2.436; the other four are 0.295-0.400, i.e. comparable to `none`). The extended
   design removes 384 columns' worth of the free block's variance while the supplied features are
   still badly misspecified, and that appears able to destabilise the Gauss-Newton path.
5. **One null leak.** At 24 free filters with `phi_tan`, the shuffled-response runs scored a mean of
   0.4/12 supplied motifs as "recovered". Small, but not zero, so the intervention criterion is not
   perfectly specific at that capacity.

## Consequence for the research direction

The next step is not a better projection but a generator in which collapse actually happens. Until a
design is found where an unconstrained free block demonstrably takes credit from supplied features,
the projection machinery is a solution without a demonstrated problem, and only its credit-assignment
property (point 3) is supported.
