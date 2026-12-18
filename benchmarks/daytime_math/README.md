# Daytime math and structural repair (CPT007–010)

Focus: support multiple general rules and genuine private residuals without
carrying sampling noise or needless interactions. This is a numerical
feature-matrix study, not a comparison with a general neural network.
Preserve earlier experiments unchanged.

See [MATH.md](MATH.md) for proofs in the fixed orthogonal regression case,
an exact quadratic edit identity, a factorization of the edit score into
additive weighted moments, the reference-scale bound, and a proposed
reversible interpolation (not yet experimentally tested).

## Reproduce

Python 3, NumPy, SciPy, scikit-learn; use sibling daytime_followup,
daytime_prospective and primitive_transfer. CPU, one BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 python residual_repair.py --out results
OPENBLAS_NUM_THREADS=1 python moment_algebra.py --out moment_results
OPENBLAS_NUM_THREADS=1 python private_memory.py --out private_results
OPENBLAS_NUM_THREADS=1 python private_memory.py --separate --out private_separate_results
OPENBLAS_NUM_THREADS=1 python private_memory.py --first 68936 --out private_fresh
OPENBLAS_NUM_THREADS=1 python private_memory.py --first 68936 --separate --out private_separate_fresh
OPENBLAS_NUM_THREADS=1 python projection_math.py --out projection_results
```

Each output folder contains per-seed/method outcomes and a parameter manifest;
grouped means when relevant. Error is held-out mean squared deviation from
noise-free outcome. Nested sample sizes, noise-sharing conditions and
methods are paired, not independent trials.

## CPT007: rank structural edits without fitting every candidate

Eight fresh seeds 68902–68909, separate exploratory smoke 68901.
Re-use the prior learned source feature bank and initial two-group
representation, selected independently of target labels. Deliberately
corrupt one or two memberships in each group by swapping a member with
a nonmember (preserve size). Clean and private-effect cases have no
corruption; private effect on the current target consists of two
additional raw features and a product, outside the two underlying
generator groups. All methods receive same observations. Training n=160
or 400, noise SD 1.5; nval=200 with independent 100-observation split
per edit round. Up to two rounds, stop after first rejected edit.
Rank three single swaps per group, fit three-by-three joint combinations
and six singles, choose best train fit, validate against incumbent
using paired one-SE. The same validation protocol for finite-change,
projected residual, exhaustive single-swap rank (not exhaustive joint
search) and random proposals.

- **Finite gain:** exact squared-loss improvement with original coefficients
  held fixed; used only for candidate ranking; refit shortlisted models.
- **Projected:** least-squares residual projection score on exact prediction
  change, heuristic for replacement. See mathematical distinction.
- **Full rank:** refit every single-swap candidate before ranking the top three.
- **Random:** top three uniformly random swaps in each group, same downstream
  proposal budget.
- **Raw residual:** raw columns screened by conditional residual correlations;
  add two columns and their full quadratic compositions with the group terms.
- **Hybrid:** compare finite-gain structure candidate and raw residual
  candidate; favor simpler validated model within one paired SE. Two
  challengers may use same validation split (heuristic not a formal test).
  A selected raw correction remains active; no more repair rounds once
  raw terms active. This is a deliberately simple baseline, not ideal.
- **Fixed** damaged model and **original** undamaged learned model reference.

Future transfer: 80 examples of a different polynomial target on the two
underlying groups, and separately a nonlinear tanh/cos/sin target with a fixed
Gaussian kernel ridge fit on the resulting representation. The latter uses
noise SD 1.0, source-reference scaling, fixed width and fixed penalty.
No current-task fitted output coefficients reused. Raw corrections retained
in the transfer representation for this test (CPT009 compares alternatives).

At 160 observations, one swap in each group:
| Method | Current error | Future80 polynomial | Future80 nonlinear | Candidate fits |
|---|---:|---:|---:|---:|
| Fixed | 2.578 | 2.658 | 1.374 | 1 |
| Random | 2.379 | 2.564 | 1.402 | 23.5 |
| Raw residual | 2.010 | 2.063 | 1.113 | 5.4 |
| Full rank | .118 | .239 | .185 | 1053.75 |
| Finite gain | .118 | .239 | .185 | 37 |
| Projected | .118 | .239 | .185 | 37 |
| Hybrid | .118 | .239 | .185 | 41 |
| Original learned | .118 | .239 | .185 | 1 |

Finite-gain and full-rank restore the same original learned representation
in 8/8 single-swap cases at both sizes. At n=160, proposal phase time
averages 0.027 vs 0.571 seconds on CPU (about 21x, not an all-in training
speed ratio). A roughly 28x candidate-fit count reduction includes the
incumbent and validation fits. Analytic screening incurs its own
arithmetic, separately recorded as a rough dominant-op proxy; not a full
matched-FLOP benchmark. Timing is local CPU wall clock and includes
proposal, ranking and validation but excludes source and future testing.

Two swaps per group (n=400): frozen current error 4.494, full-rank and
finite-gain .652, projected .831, random 4.392. Finite gain and full rank
restore 7/8, projected 6/8. Future80 nonlinear error 2.494 frozen, .392
finite-gain, .185 undamaged reference; improvement extends to the
different downstream prediction model. At n=160 finite gain restores 5/8.
Some damage remains and errors are not negligible.

Clean control: all finite-gain/full-rank runs retain their original groups,
no raw residuals or false changes in these eight seeds. Private-effect
control n=400: frozen error .817, finite-gain/full-rank .778 (one false
group change, exact original 7/8, future polynomial .412 versus .239
frozen), hybrid/raw residual .208 (original groups retained 8/8, future
polynomial .458, because irrelevant raw terms retained/overfit). Hence
**do not force a structural explanation for a truly private residual**.
The general+particular allocation needs evidence and private-term dormancy.

All cases use the same small sparse group family; corruption size and
edit family are intentionally matched. The original learned groups match
the generator groups at these seeds; no evidence this would generalize
to arbitrary unknown abstractions. Some generator choices deliberately
favor group repair; private control counters this. The separate nonlinear
transfer target does not demonstrate discovery of new nonlinear primitives.

## CPT008: exact factorized moment score

Derivation in MATH.md; weighted marginal and cross-moment contractions
replace explicit row-by-swap response matrix. Tested float64 centered
binary and real matrices d=64,256,1024, n=128,512, three trials each.
36/36 argmax matches, maximum relative score discrepancy 1.16e-15.
General real columns work without a binary assumption.

At d=1024, n=512, group size 16:
- 16,128 swap candidates, 8,257,536 candidate-response entries (63.0 MiB
  in a single float64 array).
- One pair-score matrix has 16,128 entries (126 KiB). Factorization also
  stores reference data, feature powers and temporaries, so 512x is
  the ratio of these arrays, not whole-algorithm memory reduction.
- Median-of-three CPU timing per trial, mean over three trials: real
  direct 327.6 ms / moment 192.2 ms; binary 463.7 / 283.8 ms.
  Smaller matrices often favor direct code. Timings exploratory, measured
  while other small pilots could be running and not hardware-independent.

This is an exact evidence compression for one specific fixed incumbent, not
a universal static sufficient statistic after changes. No asymptotic
subquadratic search claim.

## CPT009: private mechanisms as optional separate branches

Learn the two shared groups as before. Previous current task has raw private
effects; rank two raw candidates by conditional residual correlation,
refit and validate on 400 train and 150 validation samples, keep them
only if the gain passes one-SE. Then new target uses different coefficients
on the same shared groups, with private mechanism absent (0), half strength
(.5), or fully recurring (1). Train n=80 or 160 with independent nval=100,
noise SD 1.5. Compare never reactivating supported private columns versus
always including them versus one-/two-SE conditional activation. Previous
selection uses only previous training/validation; the test truth and
recurrence label are never passed to selection. Current/future noise and
observations paired across methods and recurrence amplitudes.

Initial 16 seeds 68920–68935 used all quadratic compositions over shared
and raw features (15 coefficients including intercept when both raw
features present). Over-complex and reluctant reactivation. After inspecting
results, proposed separate private branch: six shared coefficients plus
three private coefficients (two main, one pair product), **no cross
compositions between shared and private**. For centered binary inputs the
raw squares are redundant with intercept and main terms. Run paired
comparison on original seeds, then freeze and test both designs on
16 independent new seeds 68936–68951.

Fresh n=160:
| Method | Private absent | Half recurrence | Full recurrence |
|---|---:|---:|---:|
| Never (both families) | .088 | .218 | .610 |
| Coupled all | .264 | .289 | .357 |
| Coupled optional 1-SE | .088 | .230 | .473 |
| Separate all | .125 | .134 | .190 |
| Separate optional 1-SE | .088 | .180 | .250 |
| Separate optional 2-SE | .088 | .214 | .426 |

The separate optional design activates in 1/16 absent, 6/16 half and
12/16 full recurrence, averaging 6.19, 7.12 and 8.25 active coefficients
respectively (six when off, nine when on). Coupled optional activates
0/16, 3/16, 6/16 with 6, 7.69, 9.38 coefficients. Even separated the
optional selector misses genuine signals and always-active separate model
wins when one knows the private signal is present. At n=80 and half
recurrence optional 1-SE (.385) is slightly worse than pooled (.364).
This motivates learning a calibrated context-dependent prior rather than
assuming either universal activity or a universal hard threshold.
Dormant raw identities are retained in all comparison variants, so "never"
means never executing them, not irreversible deletion. These numbers favor
the separate branch because generator chose private effects independent of
the shared groups; test true shared-private interactions later. Cost of
retained dormant links and initial learning not included in active
coefficient numbers. Raw terms, pair composition and candidate selection
remain restricted families.

## CPT010: mathematical bias-variance check

The fixed-projection theorem in MATH.md proves a precise bias/variance
tradeoff under its assumptions: R(P)=|| (I-P)theta ||^2 + sigma^2 rank(P)/n.
A true private direction is worth adding if its squared amplitude exceeds
sigma^2/n, when that direction is specified independently of noise.
The numerical check uses 50,000 exact coefficient-noise replicates and
explicitly demonstrates failure of this threshold for choosing the largest
among 35 noisy residuals. It is not a theorem about learned deep networks,
correlated data, nonlinear changes, or all possible search states.

## Next actions

1. Test an edited representation that is not assumed to be a binary
   group membership, and private terms that genuinely interact with general
   rules. This is more important than further speed optimization.
2. Investigate soft reversible edits (MATH.md section 2): retain old
   prediction via an explicit correction, estimate interpolation from
   training only, and remove the correction when independently supported.
3. Add statistically supported low-dimensional residuals, rather than
   all polynomial cross-compositions. Assess active and dormant complexity,
   prospective transfer and matched full source + target operation cost.
4. Keep tonight's independent protocol; no model choice on test outcomes.
