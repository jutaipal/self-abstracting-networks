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

---

# Misspecification sweep: where collapse starts, and what it is not

`misspec_sweep.py`. The ablation above showed the benchmark produced no collapse, so this sweep looks
for the regime that does, by worsening the supplied features: `pert` is the SD of Gaussian noise added
to the true log-odds matrices before the learner sees them. Warm start restored (`T0 = 15`),
12 free filters, 5 seeds, nulls at the hardest level. `cos` is the mean cosine between each supplied
filter and its true log-odds matrix.

| pert | setting | excess MSE | supplied /12 | withheld /4 | leash share, supplied | cos init | cos final |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.35 | `none` | 0.367 | 12.0 | 2.6 | 0.953 | 0.991 | 0.988 |
| 0.35 | `phi` | 0.261 | 11.8 | 3.4 | 0.899 | 0.991 | 0.989 |
| 0.35 | `phi_tan` | 0.268 | 12.0 | 3.4 | 0.958 | 0.991 | 0.986 |
| 0.80 | `none` | 0.324 | 11.8 | 3.2 | 0.951 | 0.956 | 0.975 |
| 0.80 | `phi` | 0.330 | 11.6 | 2.8 | 0.883 | 0.956 | 0.972 |
| 0.80 | `phi_tan` | 0.314 | 12.0 | 2.8 | 0.957 | 0.956 | 0.973 |
| 1.50 | `none` | 0.423 | 12.0 | 2.6 | 0.927 | 0.867 | 0.926 |
| 1.50 | `phi` | 0.448 | 11.6 | 2.8 | 0.883 | 0.867 | 0.924 |
| 1.50 | `phi_tan` | 0.479 | 11.8 | 2.6 | 0.941 | 0.867 | 0.926 |
| 2.50 | `none` | 0.792 | 11.2 | 1.4 | 0.829 | 0.722 | 0.790 |
| 2.50 | `phi` | 0.758 | 11.2 | 2.0 | 0.769 | 0.722 | 0.792 |
| 2.50 | `phi_tan` | 0.692 | 11.6 | 2.6 | 0.839 | 0.722 | 0.792 |

Nulls at `pert = 2.5` are clean: excess 13.36-13.44, 0/12 supplied motifs recovered in all settings.

## 1. A collapse gradient exists, and misspecification is the knob

Under no projection the leashed credit share falls monotonically with misspecification:
0.953, 0.951, 0.927, 0.829. So the free block does progressively take over the supplied motifs'
effects as the supplied features get worse. This is the regime the earlier experiments lacked. It is
still a partial takeover, not a collapse to zero, over the range tested.

## 2. The free block never blocks feature revision — a clean negative on the mechanism of concern

Revision works and improves with misspecification: mean cosine gain (final minus initial) is -0.003,
+0.018, +0.059, +0.068 across the four levels, so the Gauss-Newton steps recover roughly 40-50% of
the cosine deficit. Crucially this is **the same in all three settings**: `phi_tan - none` on final
cosine is -0.0000 (SE 0.0020, n = 15 across `pert >= 0.8`). The worry that a free block absorbs the
residual and thereby starves the features of gradient does not happen here at any misspecification
level — not even with no projection at all. What varies between settings is only who is *credited*
for an effect, not whether the features are learned.

## 3. The tangent variant helps most where the features are worst

At `pert = 2.5`, `phi_tan` is the best of the three on all four measures, paired against `none`:
excess MSE -0.100 (SE 0.074, better on 3/5 seeds), withheld recovery +1.2 of 4 (SE 0.374, 4/5),
supplied recovery +0.4 (SE 0.245), leash share +0.010 (SE 0.023). Only the withheld-recovery
difference exceeds about 1.5 SE, so the honest claim is that the extended projection helps recover
the *unsupplied* mechanisms when the supplied ones are badly wrong, and the rest is suggestive.

At the intermediate level `pert = 1.5` it is a trade-off instead: `phi_tan` holds credit
(+0.014, 4/5 seeds) but costs prediction (+0.056, better on only 1/5).

## 4. `phi` alone is now wrong in seven conditions out of seven

Residualising against the feature span alone lowers the leashed credit share at every misspecification
level (-0.054, -0.068, -0.044, -0.060) and in both ablation conditions (-0.053, -0.069), never
rising above `none` on more than 1 of 5 seeds in any of them. Including the feature tangent removes
the effect every time. This is the most robust finding in the whole directory.

## Where this leaves the direction

Two of the three motivating worries are now answered negatively for this model class: the free block
does not take over when the features are reasonable, and it never stops them being revised. What
survives is narrower and better supported — *attribution*, not learning, is what residualisation
protects, and the feature tangent is required for it to protect attribution rather than damage it.
Whether attribution matters for the project's real objectives (mechanism recovery measured by
intervention, transfer of supplied knowledge) is a separate question these runs do not settle.

---

# The learning spectrum on an out-of-family generator

`spectrum_test.py`. Every run above put PWM filters beside PWM features, so the free block could only
do what the feature family already does. Here the generator contains structure no PWM max-pool can
express and the free block is given channels that can express it, so the free block has a real job
and the three points of the spectrum can be compared on the same data.

Generator: `sum_k beta_k maxpool_k + 0.15 * maxpool_0 * maxpool_3 + 0.80 * count_1 + N(0,1)`.
Variance decomposition on seed 0: main effects 9.16, interaction 1.22, multiplicity 0.98; the supplied
main effects alone explain 78% of the signal, so 22% is outside the feature family. The interacting
pair and the multiplicity motif are all *supplied* motifs, so features-first has the right parts and
the wrong function of them. Supplied features are perturbed at SD 0.8.

Free-block channels from 12 free filters: max-pool score, soft site count, and the 15 pairwise
products of the first 6 filters (52 columns with the leashed block). The filters are revised by
Gauss-Newton through the max-pool channels only; the count and product channels are recomputed each
step but do not contribute to the filter gradient — a documented partial-gradient approximation.

| arm | excess MSE | supplied /12 | withheld /4 | rarest 6 /6 | leash share |
|---|---:|---:|---:|---:|---:|
| `leashed_only` (features-first) | 1.354 | 10.2 | 0.8 | 2.6 | 1.000 |
| `none` (intermediate) | **1.164** | 10.2 | **2.2** | 4.0 | 0.954 |
| `phi` | 1.222 | 10.6 | 1.6 | 3.6 | 0.898 |
| `phi_tan` | 1.214 | 10.4 | **2.2** | **4.2** | 0.950 |
| `free_only` (end-to-end-like) | 5.540 | 2.2 | 1.0 | 1.2 | 0.000 |

Nulls clean: shuffled-response excess 10.4-11.2, 0/12 supplied motifs recovered in every arm.

## 1. The intermediate point beats both ends, and it is the strongest result here

Against features-first, paired per seed: excess MSE **-0.190 (SE 0.053, better on 5/5 seeds)**,
withheld-motif recovery **+1.4 of 4 (SE 0.245, 5/5)**, rarest-six recovery **+1.4 (SE 0.245, 5/5)**,
with supplied-motif recovery exactly unchanged (10.2 vs 10.2). The free block adds mechanisms without
disturbing the supplied ones, which is the division of labour the design intended. Against
`free_only`, every leashed arm is better by a wide margin (1.16-1.22 vs 5.54), but that arm has to
discover 12 motifs from scratch within the same 60 Gauss-Newton steps and no warm start, so the fair
statement is *at matched budget*, not that end-to-end cannot reach this.

## 2. With a genuinely out-of-family free block, residualisation stops paying

`none` is now the best arm. `phi_tan - none` is +0.050 excess MSE (SE 0.025, better on 1/5) with
identical withheld recovery, and `phi - none` is +0.058 (1/5) and **-0.6 withheld motifs (SE 0.245,
0/5)**. The leash-share ordering is unchanged — `phi` 0.898 against `none` 0.954 and `phi_tan` 0.950,
now 8 of 8 conditions — but when the free block is doing work the feature family cannot do,
projecting it off the feature span costs recovery and buys nothing. The projection machinery earns
its place only in the same-family, badly-misspecified corner identified in the sweep above.

## 3. What is not measured

`rec_pair` and `rec_mult` saturate at 1.0 for every leashed arm because they test intervention
recovery of the motifs that *participate* in the out-of-family terms, not of the interaction and
multiplicity effects themselves. So the claim that the free block captures the out-of-family
structure rests on excess MSE alone. A direct test would intervene on the second site of a pair and
on added copies of the multiplicity motif. Excess MSE also remains far above zero in every arm
(1.16 against a noise floor of 1.0 in excess terms is a residual of the same order as the
out-of-family variance), so most of that structure is still unexplained.

Five seeds; single generator, single noise level, one free-block design.

---

# Direct tests of the out-of-family effects, and a capacity sweep

`oof_eval.py`. The spectrum result above inferred out-of-family capture from excess MSE alone. These
two contrasts test the out-of-family terms directly, and one of them turns out not to be a valid
measurement.

**Interaction**, as a difference in differences on matched backgrounds:
`DiD = [f(i+,j+) - f(i+,j-)] - [f(i-,j+) - f(i-,j-)]`, where `+` inserts the motif and `-` inserts a
position-shuffled version at the same place. Main effects and the multiplicity term cancel exactly,
so the truth is the `gamma * maxpool_i * maxpool_j` term alone.

**Multiplicity**, one real site against two at non-overlapping positions, scored as the fraction of
the count component that the model's contrast captures.

| arm | excess | interaction true | captured by leash | by free | captured fraction | recovered /1 |
|---|---:|---:|---:|---:|---:|---:|
| `leashed_only` | 1.354 | 0.955 | 0.103 | 0.000 | 0.045 | 0.0 |
| `none` | 1.164 | 0.955 | 0.098 | 0.003 | 0.063 | 0.0 |
| `phi` | 1.222 | 0.955 | 0.108 | -0.051 | -0.004 | 0.0 |
| `phi_tan` | 1.214 | 0.955 | 0.084 | -0.004 | 0.021 | 0.0 |
| `free_only` | 5.540 | 0.955 | 0.000 | 0.107 | 0.075 | 0.0 |

## 1. No arm recovers the interaction, including the one built to

Recovery is **0 of 5 seeds in every arm**. Per-seed captured fractions run from -0.42 to +0.46 with no
consistent sign, and the free block's own contribution to the contrast is indistinguishable from noise
(-0.065 to +0.046 across seeds for `none`). `free_only`, which has the product channels and no leashed
block competing for the effect, captures -0.02 to +0.19. The small positive leakage in the leashed
column (about 0.10) is what a linear readout on max-pool scores can mimic of a product through
correlation, not interaction learning.

This overturns the reading in the previous section. The intermediate arm's advantage over
features-first is **not** out-of-family capture. The interaction and multiplicity terms carry 22% of
the signal variance and remain essentially unmodelled by every arm, which is also why excess MSE stays
near 1.16 against a noise floor of 1.0.

## 2. The multiplicity statistic is invalid, and the null proves it

Shuffled-response runs score `mult_captured` at 0.769, 0.651, -1.042, -0.896, 0.781 on the five seeds
— almost exactly the values obtained analytically by predicting zero for the contrast
(0.796, 0.649, -1.093, -0.914, 0.691). A model fitted to shuffled labels predicts a flat contrast, and
on this statistic that scores `1 - |true| / |count part|`, which is large whenever the true contrast
is small. The cause is in the generator: adding a second real site raises the motif's max-pool score
as well as its count, so `beta_c * delta_max` largely cancels `delta * delta_count`, and for the
seeds where `beta_c` is negative the true contrast sits near zero. **No claim is made from the
multiplicity numbers.** The fix is to choose a multiplicity motif with positive `beta`, or to place
the second copy as a weakened site so that the max is unchanged while the count still increases.

## 3. Free capacity buys in-family discovery, not out-of-family capture

Sweeping the free block on arm `none` (filters 4, 8, 12, 20; products over the first `min(6, m)`):

| free filters | excess | supplied /12 | withheld /4 | rarest 6 /6 | interaction recovered | leash share |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.243 | 10.2 | 1.0 | 2.8 | 0.0 | 0.968 |
| 8 | 1.259 | 10.4 | 1.0 | 3.0 | 0.0 | 0.964 |
| 12 | 1.164 | 10.2 | 2.2 | 4.0 | 0.0 | 0.954 |
| 20 | 1.178 | 10.6 | 2.4 | 4.4 | 0.0 | 0.935 |

Withheld-motif and rare-stratum recovery rise with capacity (1.0 to 2.4 of 4, and 2.8 to 4.4 of 6)
while excess MSE is flat beyond 12 filters and shows no reliable trend per seed, and the interaction is
never recovered at any capacity. So what the free block contributes is **more features of the same
kind**, scaling with how many it is allowed.

## What this means for the direction

The intermediate point still beats features-first and free-only on prediction and on rare-mechanism
recovery, and that result stands. But the mechanism is in-family feature discovery, not the
intermediate expressiveness the design was built to provide. As tested, "intermediate dimensionality"
has delivered "more PWMs", and the out-of-family promise is unmet.

The most likely cause is in the learner rather than the idea: the count and product channels receive
**no filter gradient** (the documented partial-gradient approximation), so the free filters are shaped
only by what their max-pool channels explain, and the product channels are then products of filters
that were never optimised to interact. Fixing that — a full gradient through the product and count
channels — is the next thing to try, and it is a prerequisite for any claim about out-of-family
capture from this family of experiments.

## Spectrum v2: exact free-block gradient, and footprint-structured interaction channels (25 Dec 2026)

Model: Claude Sonnet 5.5 (prompt log: `prompts` branch, `2026-12-24-intermediate-dimensionality.md`).
Code: `spectrum_v2.py` (learner, generator, evaluation, resumable driver), `analyze_v2.py`.
Data: `v2_*` (helical generator, 5 seeds, includes shuffled-response nulls), `v2c_*` (controls, 3 seeds),
`v2p_*` (helical-period mismatch, 3 seeds), `pilot_summary.csv`, `v2_means.csv`, `v2_paired.csv`.
The only difference between the committed `spectrum_v2.py` and the file that produced the results is the
`sys.path` line (environment-specific absolute path replaced by the file's own directory).

### Question
(1) Does giving count and product channels of the free block their exact filter gradient let the
intermediate architecture capture interactions? (2) Would a structured, shared-rule interaction block
with a per-motif structural prior (the role a PFMC2 footprint atlas could play) help, and how accurate must the
prior be? PFMC2 itself (jutaipal/TFin3D branches `pfmc2-*`, written by another agent) was read but **no
PFMC2 atlas value was used here**: the prior is a synthetic face angle per motif with controlled error.

### Design (changes relative to `spectrum_test.py`, which is untouched)
- New generator. f = sum_k beta_k maxpool_k + gamma * sum_{i<j} o_i o_j (h_ij - clash_ij), o = soft site occupancy,
  h_ij = -cos(phi_j - phi_i + 2 pi (p_j - p_i)/10.5) (`helical`), a spacing window around 15 bp (`window`, wrong rule),
  or gamma = 0 (`null`). gamma is calibrated per seed so the interaction term has variance 1.0 (main effects ~9-13, noise 1).
  Multiplicity and the old product-of-max-pools terms are removed.
- Free block: max-pool, soft-count and pairwise-product channels, now with the exact filter Jacobian
  (`free_partial` arm = old max-pool-only gradient, `free_full` = exact).
- `fp` channels: two shared-rule channels (helical synergy, steric clash) summed over all pairs of the 12 leashed filters,
  using a per-motif angle phi_hat = phi + N(0, sigma_phi): `fp0` oracle, `fp45`, `fp90`, `fprand` (uninformative).
  The filter gradient flows through site occupancy only; positions are treated as constants (documented approximation).
- Readout re-solved at the final filters (v1 did not). Free and fp channels enter after T0 = 15 of 60 steps.
- Metric `pair_captured`: matched sequences with motifs i, j planted at the best vs worst true spacing in 12-40 bp;
  predicted / true contrast, pooled over the 15 pairs of the six most frequent motifs. `pair_rec` = pairs with ratio in [0.5, 1.5].

### Verification
Scores, argmax and tangents identical to `projection_test.py` (max abs diff 0.0). Full free-block Jacobian vs central
finite differences: relative error 1.9e-10; the old max-pool-only gradient is off by 100% of the signal on this
channel set. fp-channel derivative vs finite differences: 1.2e-10 (syn), 1.9e-10 (clash). 20 duplicated fits are bit-identical
(max abs difference 0.0); the seed-0 grid rows equal the separately run pilot exactly. Shuffled-response nulls (4 arms x 5 seeds):
0 of 12 supplied and 0 of 4 withheld motifs recovered, pair_captured -0.015 to -0.007, mean |pair contrast| 0.024-0.029
(real fits >= 0.095).

### Results (helical generator, 5 seeds; mean excess test MSE, noise variance 1 subtracted)
| arm | excess | pair_captured | pairs recovered /15 | withheld motifs recovered /4 |
|---|---:|---:|---:|---:|
| leashed_only | 1.667 | -0.054 | 0.8 | 0.4 |
| free_partial | 1.448 | -0.041 | 0.8 | 2.0 |
| free_full | 1.541 | -0.048 | 0.6 | 1.0 |
| fp0 (oracle angles) | 1.241 | 0.931 | 13.2 | 0.6 |
| fp45 | 1.454 | 0.259 | 4.0 | 0.6 |
| fp90 | 1.551 | -0.026 | 0.8 | 0.4 |
| fprand | 1.555 | -0.049 | 0.6 | 0.4 |
| free_fp45 | 1.252 | 0.276 | 4.2 | 1.4 |
| free_only | 8.615 | 0.012 | 0.2 | 0.2 |

Paired contrasts (mean, SE; seeds lower/higher):
- Exact gradient did not help. free_full - free_partial: excess +0.093 (SE 0.101; 3 lower, 2 higher); withheld-motif recovery -1.0
  (SE 0.316; 4 lower, 0 higher); pair_captured -0.007 (SE 0.016). Position-blind product channels capture none of the
  interaction with or without the exact gradient (free_full - leashed_only pair_captured +0.006, SE 0.005).
  On this generator the exact gradient therefore did not help and cost in-family discovery. This does not test the earlier
  generator (interaction = product of two max-pool scores, which product channels can in principle express), so whether the partial
  gradient caused the earlier 0/5 interaction result remains untested.
- Structured channel: fp0 - leashed_only excess -0.427 (SE 0.027; 5/5 lower), pair_captured +0.985 (SE 0.101; 5/5 higher).
  fp45 - leashed_only: -0.213 (SE 0.006; 5/5), +0.313 (SE 0.065; 5/5).
- Part of the gain is angle-independent. fprand - leashed_only excess -0.112 (SE 0.008; 5/5) comes from the steric-clash channel
  (generator contains a clash term in every interacting variant). The angle information adds fp45 - fprand -0.101 (SE 0.009; 5/5)
  and fp0 - fp45 -0.213 (SE 0.023; 5/5). At 90 degrees error the angle information is gone (fp90 - fprand pair_captured +0.02).
- Complementary with the free block: free_fp45 - fp45 excess -0.201 (SE 0.065; 5/5) with withheld recovery +0.8 (SE 0.200; 4 higher);
  free_fp45 - free_full excess -0.289 (SE 0.036; 5/5).
- Free block still helps on its own vs features-first: free_full - leashed_only excess -0.126 (SE 0.064; 5/5), withheld +0.6 (SE 0.245).

Controls (3 seeds):
- Wrong rule (`window`): all fp arms equal, including fprand (excess 1.481 vs leashed_only 1.712; -0.231, SE <= 0.002, 3/3), i.e. the clash channel only;
  pair_captured ~0 for every arm (fp0 -0.013, SE 0.013). A wrong angle rule is harmless (no spurious capture) but not helpful.
- No interaction (`null`): fp arms vs leashed_only excess +0.001 (SE 0.001), predicted pair-contrast magnitude +0.000 (SE <= 0.001): the structured
  channels invent nothing. free_full - leashed_only: excess -0.239 (SE 0.084; 3/3), withheld +1.3 (SE 0.667).
- Period mismatch (true 10.2, assumed 10.5): pair_captured fp0 0.640 (matched period 0.931), fp45 0.191, fprand -0.014;
  fp0 - leashed_only excess -0.331 (SE 0.009; 3/3).

### Interpretation (demonstrated / not demonstrated)
Demonstrated (synthetic): position-blind free product channels cannot represent phase-dependent interaction regardless of gradient;
a two-parameter shared-rule channel can, if its structural prior is roughly right (error <= ~45 degrees gives a partial capture, 90 degrees none);
it costs nothing when no interaction exists, and it is robust to a wrong rule but not helped by it; it is complementary to a free block.
Not demonstrated: that real interactions follow this rule; that any PFMC2 footprint has the accuracy mapped to these angle errors; any benefit on DREAM/PWM500
or any real expression data (ai-gpu was offline). The fp channel has the same functional form as the generator (oracle arm is circular by design); the informative
quantities are noise and period tolerance and the controls. Seeds: 5 (helical), 3 (controls, period). `lam` selected the grid maximum (10) in most fp fits, so ridge strength was not fully tuned.
The exact-gradient result is a single learner configuration (eta 0.5, 60 steps); it may differ under another schedule.
Speculation: a PFMC2-style atlas could supply the per-motif prior and the clash geometry in real data.

### Next
Test on real data (DREAM or PWM500 with spacing-aware footprints for supplied PWMs) when ai-gpu is back, with a spacing-shuffled control; replace the synthetic
angle error by the real atlas error on a held-out structure set.

## Real data: Agarwal lentiMPRA, footprint-structured pair channels (26 Dec 2026)

**Question.** Do shared-rule pair channels built from TFin3D footprint geometry (clash overlap, 7-18 / 19-36 bp spacing windows, helical phase) improve leashed (48 Tier-1 atlas PWMs) or leashed+free models on real 200-bp human elements? Code: `agarwal_pair_channels.py` (commit fce9e2d), analysis `analyze_agarwal.py`, raw per-fit results `agarwal_results/agarwal_summary.csv` (102 fits, sha256 a52e4786...0224b), paired contrasts `agarwal_paired.csv`, means `agarwal_means.csv`.

**Design.** Joint lentiMPRA (Zenodo 10558183, Tables S7+S9, 55,338 elements), targets = HepG2/K562/WTC11 element specificity scores (assumed to equal the other thread's y_hep/y_k562/y_wtc; not verified). Official folds: train from 1-7, validation from 8 (5000 sampled), test = folds 9-10 (11,074). n_train 4000 and 30000; seeds 0-4 (seed changes subsample, init); 40 / 20 epochs, 3 warm-up epochs with extra blocks gated off, early stopping on validation. Arms: leashed; free (24 free filters); fp_all (clash, near, far, helical); fp_all_free; fp_all_shuf and fp_all_free_shuf (spacing-shuffled control: positions and strands permuted among motifs within each sequence, site scores and occupancies kept); fp_nofp (spacing windows only); fp_atlas (clash + helical); free_only. Shuffled-response nulls for leashed, fp_all, fp_all_free (2 seeds). Self-tests: channels equal a plain python loop (max diff 1.3e-6); same-seed runs identical with deterministic cuDNN.

**Results (mean Pearson r over 3 outputs; paired by seed; SE over 5 seeds).**
- n=4000: leashed 0.378, free 0.387, fp_all 0.369. fp_all - leashed -0.0086 (SE 0.0008, 0/5); fp_all - fp_all_shuf -0.0057 (0/5); free - leashed +0.0086 (SE 0.0034, 4/5); free_only 0.324.
- n=30000: leashed 0.463, free 0.461, fp_all 0.468. fp_all - leashed +0.0049 (SE 0.0002, 5/5), but fp_all - fp_all_shuf only +0.0008 (SE 0.0003, 4/5) and fp_all - fp_nofp +0.0006 (4/5); fp_atlas - fp_all -0.0006 (0/5). fp_all_free - free +0.0037 (5/5) but fp_all_free - fp_all_free_shuf +0.0002 (SE 0.0012, 3/5).
- Learned channel weights are tiny (|w| <= 0.005 in standardised units).

**Interpretation.** *Demonstrated:* adding pair channels helps at n=30000 (+0.005 r), but ~85% of that survives when spacing is shuffled, so it is a generic co-occupancy/pair-count effect, not footprint geometry; geometry-specific increment <= 0.0008 r. At n=4000 the channels hurt (overfit). The free block helps only at small n. *Consistent with* the other thread's negative helical-phase result on Sahu yeast data. *Not shown:* any gain from atlas clash or helical phase. Speculation: positions were treated as constants and geometry is axial/azimuthal only, so a richer 3D clash model could differ.

**Limitations.** (1) The shuffled-response null is not zero at n=30000 (r = 0.07-0.09, equal across arms) because early stopping uses real validation labels; arm contrasts under the null are ~0 (fp_all - leashed -0.001) but absolute r has an optimistic floor of this size. (2) Their reference (no_nuc 0.3815, two_zone 0.3941) used 1500 validation sequences and a different model, so only loosely comparable; none of my arms at n=4000 exceeds 0.387. (3) Single learner configuration, no tuning of channel scale or thresholds; the near/far windows were chosen from the other thread's K562 dip (7-18 bp), not fitted here. (4) No CNN end-to-end baseline and no DREAM or PWM500 tracks.
