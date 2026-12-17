# Conditional interaction revision results

Protocol c20ccfc; source 8fff9ad, executed exact committed function
on 16 fresh seeds 26401–26416 in four batches. 64 scenario-seed
records, 320 target-prefix records. No target labels used for
source selection. Same generator, data, priors and final fit as
the earlier experiment. Proposal/selection factor crossed; the
only changes are the source evidence used for candidate directions,
and the source-validation criterion. Soft residual models have
the same total prior trace, but full-dimensional coefficient
capacity (not matched sparse execution). No actual sequence data,
training-compute matching, or multiple successive reconstruction
steps. Maximum final-fit CG iterations 68, convergence checked.

| Method | Additive | Stable | Changed | Private |
|---|---:|---:|---:|---:|
| Frozen/original partial |.93595|1.59699|4.47609|4.95615|
| Raw proposal, fitted endpoint |.99390|1.61425|3.50138|3.97792|
| Joint proposal, contrast score |1.01370|1.71877|3.02806|3.49451|
| Joint proposal, fitted endpoint |.93595|1.59699|2.38475|2.86837|
| Joint proposal, endpoint, soft residual |1.12309|1.84668|2.30256|2.77530|
| Frozen soft |1.12309|1.84668|3.45753|3.92799|
| Raw covariance shrinkage + soft |1.13982|1.84172|3.03975|3.50777|
| Full isotropic joint ridge |1.62621|3.47958|3.27111|3.73049|
| Full empirical covariance ridge |1.71267|3.40525|3.39366|3.88048|
| Oracle pair support/span |.28007|.48799|.54441|1.01231|

Mean excess squared coefficient risk across 35 held-out contexts.
The combined hard method reduces changed risk 46.7% vs frozen and
27.1% vs full isotropic; soft 48.6% and 29.6%. Both beat joint
isotropic on 15/16 changed seeds. Original partial retains old
span on all 16 changed seeds; new hard method retains old in 4,
chooses 2 retained dimensions in 7, 3 in 4, 1 in 1. Stable and
additive retain old span on all 16. No claim that selected k
recovers exact underlying TF motif identity. Changed active-pair
coefficient risk: frozen 3.50676, joint isotropic 1.55024, hard
1.38966, soft 1.07403. Null pair risk: .24603, .43704, .24711,
.29712 respectively. Conditional pair test recovers mean .75/5
changed active pairs vs .0625 old and .3125 full; no false calls
observed. Independent F tests are not used to prune the new
models, and have low absolute power. Stable soft worsens error.
At 16 target examples, changed hard 1.05731, soft 1.03078,
joint isotropic 1.32099, frozen 1.44803. All reach predeclared
threshold 1 at 64 in changed/private; no sample-count advantage
on this grid. Private triple remains invisible in source data;
the improved lower-order predictions do not recover it.

Most important limitation: conventional covariance-shrinkage
comparators above use raw contrast evidence. A stronger control
must receive the same joint nuisance-adjusted coefficient
proposals and fitted-endpoint validation. The new method is
a standard constrained empirical-Bayes-style estimation procedure
in this model; no claim of novelty or general superiority. The
next comparison is predeclared separately.