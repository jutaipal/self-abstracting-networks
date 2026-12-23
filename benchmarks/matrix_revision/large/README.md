# Wide-bank independent evidence experiment

21 December 2026. The unmodified [submitted source](run.py) and
[raw Mac archive](matrix_large.zip) are preserved here. The uploaded log
reached 864/864 jobs and printed the final archive path.
SHA-256 of matrix_large.zip:
c9b2b7b34d71f7e64e0dc06935393ee304c11aeb4d46b986acb2480ae7f35cf6.
SHA-256 of original matrix-large.log:
ed28158bd79f13efc377c8856b8a093b21954e4969690f59bd24fc7d2764c06b.
The original log remains in the user's files; its local path is omitted
from the public repository. Torch 2.8.0, NumPy 2.0.2.
[Audit and summaries](analyse.py), [all means](means.tsv),
[signal](signal_means.tsv), [permutation](null_means.tsv),
[paired contrasts](paired.tsv.gz).

## Design and outcome

Twelve seeds 15001–15012, 32, 128, 512 and 2048 raw dimensions grouped
into four-dimensional families, three per-block fitting sizes (128,
512, 1024), three anchor/weak coefficient ratios (120, 400, 1000) and
whole-label permutations. Each job has five methods, for 4,320 fits in
864 jobs. The audit confirms archive integrity and exact manifest
coverage, unique rows, finite metrics and valid counts. All methods
receive known root and family membership. The unknown three active
families and their nonlinear projection directions are not given to
the fitting code. Correlation is within families. Different families
are independent. Test rows and intervention replacements are independent.

At p=2048, block n=512, the following means average the 36 original-label
jobs over three ratios and twelve seeds. There are 512 families and
three true effects. One block of 512 rows learns all directions. The
second assesses their support. Most readouts fit all 1536 training
rows. independent_strict fits just 512 from the separately reserved
third block.

| Method | Clean MSE | Net skill | Recovered of 3 | Decoy MSE | Readout ms |
|---|---:|---:|---:|---:|---:|
| raw_ridge | .330018 | -2.21065 | 3 | 1.250e-3 | 64.60 |
| learned_ridge | .075963 | .27235 | 3 | 2.162e-4 | 19.92 |
| same_evidence | .025271 | .75910 | 3 | 2.053e-5 | 20.15 |
| independent_evidence | .020966 | .80011 | 3 | 4.511e-6 | 18.48 |
| independent_strict | .020759 | .80295 | 3 | 2.161e-6 | 16.73 |

Independent_evidence improves mean clean MSE by 17.0% and decoy
power by 78.0% relative to same_evidence with an identical readout
budget. Its paired net gain is .0410 (descriptive 95% seed-clustered
bootstrap interval [.0384, .0436]); all 12 seed-level averages improve.
There is no increase in the number of recovered mechanisms at this
sample size. Comparing independent_strict with independent_evidence
shows a small net gain .00284 [.00063,.00502] and a clean MSE difference
-.000206 [-.000441,.000034]. Report this separately because readout
budgets differ. The intervals resample twelve seed indices and
average within each seed over ratios before resampling. No multiple
comparison adjustment.

At small width (32 dimensions, block n=1024), raw_ridge performs better
than independent_evidence (MSE .00841 vs .01995, net .921 vs .805).
At 2048 dimensions and block n=128, independent evidence improves net
relative to same_evidence (.681 vs .655) but recovers fewer of three
(2.47 vs 2.67). The evidence primarily supports better suppression
of decoys when the candidate bank is wide.

## Falsification and scope

The full whole-label permutation is a serious remaining failure.
At p=2048, n=512, independent_evidence and independent_strict have
mean false response MSE 1.529 and .868 per decoy respectively.
Their mean net skills are -3829 and -2195. Relative clean MSE
(normalised by the nominal anchor coefficient squared) is near one:
1.010 and 1.005. This is poor generalisation, despite independent
screening. A noise-driven coefficient of order the anchor strength
can create large absolute false responses. The sigmoid gate uses
variance-normalised marginal evidence and has nonzero permission
even when evidence is weak. Absolute residual noise can be large.
There is no dedicated weak-signal-null case in this run.

The masking ratio requires careful interpretation. For a fixed known
root r, residualising with I - rr^T/(r^T r) cancels any multiple of r
exactly. That is performed before learning, gating and fitting the
conditional readout. The ratios change both the sampled data (seed
includes ratio) and root amplitude, but the latter is algebraically
removed on original-label blocks. These experiments do not
demonstrate escape from an unknown or imperfect dominant mechanism.
Under permutation the known root cannot remove the shuffled large
amplitude signal. Permutation results are therefore a critical stress
test with a different residual variance from the signal cases.

The gate scores marginal directions after the known root is removed.
The alternative detectors use tanh of one learned projection per
supplied family. Arbitrary hierarchy, multi-feature splitting,
merging, conditional orthogonal basis and matrix-only inverse
recurrence remain outside this implementation. The raw ridge
comparison uses fixed sum-scale penalty 1 (no tuning). It is weaker
than a tuned nonlinear baseline. The comparison of independent_evidence
with same_evidence is matched and isolates the evidence block used.
Time in raw.tsv begins after the shared detector exploration, so speed
and computation-to-solution claims for the full algorithm are unsupported.

## Numerical warnings and verification

The Mac log includes 12 RuntimeWarning entries at the construction
of the clean target: four each for divide by zero, overflow and invalid
value encountered in matmul. The inner tanh responses are bounded and
their signed sum is bounded by 3 in exact arithmetic. This makes
these warnings unexpected. The archive alone cannot establish their
cause or guarantee their harmlessness. All output metrics are finite.
An independent [NumPy replay](replay_numpy.py) using analytic derivatives
reproduces 30 fits from six jobs (including both permutation states and
the largest width). [Replay differences](replay.tsv) meet relative
tolerance 1e-7, absolute 1e-8 against the archived values. This is a
different implementation from Torch on the Mac. The warnings are
retained in this report. No source or raw data changed.

## Recommendation

Investigate independent scoring in the same-data versus independent-data
comparison with a strong matched baseline, and decouple the variance
used for testing from an absolute prior on effect amplitude.
Before claiming improved mechanism discovery, test weak-signal nulls,
uncertain strong features and correlated families. An independently
assessed, conditional residual head should be challenged by these null
cases before widening the architecture further.
