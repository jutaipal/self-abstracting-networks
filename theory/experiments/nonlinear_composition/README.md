# Nonlinear held-out TF combinations: results

17 December 2026. Protocol committed before execution 75f73c5,
source aed18ae. The exact committed JS experiment function was
executed in eight four-seed batches; standalone Node wrapper was
not separately run. All 32 seeds completed in four paired
scenarios (128 scenario-seed records; 640 target-prefix records
with ten method risks each). The JSON batches retain pair risks,
selected bank indices, confirmation calls and joint-fit CG
iterations (maximum 68, convergence checked in source). Summary
in summary.json. Source contexts have idealized coefficient
observations, not raw DNA. Targets use Gaussian regression.
No held-out targets used for selection.

## Zero-shot generalization

Mean excess squared coefficient error across 35 unseen triple
and quadruple combinations per seed. Lower is better.

| Method | Additive | Stable pair span | Changed pair span | Private triple |
|---|---:|---:|---:|---:|
| Additive only |.27392|4.73278|5.46395|5.92449|
| Frozen old bank |.95341|1.66152|4.28819|4.75617|
| Pair PCA |1.18183|3.68675|3.75925|4.25081|
| Partial revision |.98281|1.75982|4.27661|4.74763|
| Continuous regularized PCA |.95456|1.67532|4.24521|4.72030|
| Full joint isotropic ridge |1.56954|3.51382|3.25753|3.72356|
| Full joint empirical covariance ridge |1.67012|3.39378|3.29432|3.79527|
| Partial revision + confirmed pairs only |.27392|3.45927|5.08994|5.55168|
| Oracle pair span and support |.27392|.55109|.51970|.98098|

Oracle has true span and active support, not true coefficients.
All models use the same estimated old main-effect prior. Joint
isotropic ridge's prior variance is fixed and matched to the
planted mixture second moment. Partial retains all four old
directions in 28/32 changed seeds (one retains zero, one two,
two three); stable retains four in 30/32. The source-validation
rule is too conservative to reconstruct the changed span.
Partial's mean changed risk improves only .27% over frozen
and is 31.3% higher than full isotropic ridge. No special
self-abstraction advantage in this experiment. Full isotropic
ridge is 24.0% lower than frozen; the much lower oracle risk
suggests that better discovery of support and reusable directions
could help, not that it necessarily will. Stable bank and
additive-only controls demonstrate where the structure is useful.

## Independent pair tests

Five active pairs per nonadditive seed, 15 hypotheses, projected
central chi-square bound with nominal familywise alpha .05 per
pipeline. D/C choose the bank, F is fresh for the tests; source
vertex overlaps induce correlated contrast noise, allowed by
the union bound. Full-coordinate test uses dimension 24.
Mean number of true pairs called:

| Test | Stable | Changed |
|---|---:|---:|
| Frozen rank four | .78125 | .21875 |
| Partial rank four | .81250 | .25000 |
| Full coordinates | .31250 | .21875 |

Zero false calls observed across all seeds and scenarios for
each procedure. The private condition has identical source
measurements and calls to changed, not independent repetitions.
Zero observed false calls is not proof of zero error. Under
stable sharing, projected detection is more powerful than full
coordinates, but still recovers only about 16% of active pairs.
Under changed sharing, this gain almost vanishes. Restricting
the fitted bank to confirmed pairs substantially harms prediction
in nonadditive conditions. A valid rejection rule need not be a
good hard selection rule. Preserve unresolved pair evidence
and use provisional shrinkage; do not interpret nonsignificance
as absence. Confirmation here tests pair existence; the fitted
coefficients reuse all data and have no separate endpoint-risk
certificate.

## Few-shot adaptation

Fixed target {0,1,2}, error threshold 1.0. Same ridge around
each source prediction, variance .2. First tested target sample
count reaching mean risk <=1.0:

| Method | Additive | Stable | Changed | Private |
|---|---:|---:|---:|---:|
| Target-only |64|64|64|64|
| Additive only |0|64|64|64|
| Frozen |0|0|64|64|
| Partial |0|4|64|64|
| Regularized PCA |0|0|64|64|
| Full joint isotropic |64|64|64|64|
| Oracle |0|0|0|64|

The coarse sample grid does not establish exact minimal sample
counts. On changed truth at 16 examples partial risk 1.4370,
joint isotropic 1.3156, target-only 3.8786. All converge toward
similar risks at 128 with unrestricted adaptation. At zero
target examples private triple adds approximately 4 to target
risk (oracle .41223 -> 4.40045; difference includes cross term),
although source data are identical. Its average cost over all
35 held-out contexts is smaller because only four contain the
triple (one triple plus three quadruples). No learner can infer
its independent direction solely from these low-order source
data. This illustrates the identifiability theorem, not a
general neural limitation.

## Interpretation and next controlled step

The experiment learns which degree-two coefficients are useful
within a supplied language, not the language itself. Joint ridge
is a strong positive control. A weakness in the present revision
pipeline is that it estimates directions from noisy marginal
Möbius contrasts, whose errors share noisy lower-order terms,
then validates prediction from those noisy contrasts. The
source score does not directly optimize the risk of the final
jointly fitted model. Next isolate two changes in a fresh
predeclared factorial ablation: use residual pair coefficients
from a joint nuisance-adjusted fit for proposals vs raw contrasts;
select the bank via independent prediction of a jointly fitted
candidate vs the current contrast projection criterion. Keep
the same rank, priors, data and final joint fit. Test soft
retention of unresolved effects instead of hard significance
pruning. Use an independent source split for actual
confirmation. No new high-dimensional/biological claim, no
matched training compute, no nonlinear grammar discovery.
