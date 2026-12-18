# Predictive theory for multiple objectives and related tasks

## Scope

Motivated by the statistical evaluation properties of the public EPIC
benchmark (two objectives, related tasks, replicate measurements, held-out
regions), the following is generic numerical prediction theory. No DNA,
sequence modelling, competition data, or submissions are used in the
experiments here. Reference for the task definitions:
https://epic.autosome.org/docs/performance-evaluation-metrics
and https://epic.autosome.org/docs/general-rules . The public benchmark
uses average precision for presence and Spearman on positive observations;
one submitted scalar score contributes to both. Its actual regression
uses dense ranks for tied counts. The continuous-population ranking theorem
below is consequently a useful mathematical analogue, not a proof of an
optimal EPIC submission or leaderboard score.

The goal is to identify reliable general representations, retain real
particular mechanisms, and improve independent prediction. Assumptions
for each result are stated explicitly.

## 1. Detection and conditional magnitude can demand incompatible orderings

### Theorem 1 (expected average precision)

Fix n item covariates. Let binary labels be conditionally independent
Bernoulli random variables, with probabilities p_i. Define average
precision (AP) for a total ordering as the average of precision at
each positive item, zero if all items are negative. With no prediction
ties, ordering the items by decreasing p_i maximizes conditional
expected AP.

Proof: consider adjacent items a and b at positions i and i+1, and
condition on all other labels. Swapping leaves AP unchanged if the two
labels agree. If one is positive and the other negative, let C be the
number of earlier positives and M the total positive count (including
the one in this pair). The difference between positive-first and
negative-first AP is

\[
 K=\frac{C+1}{M}\left(\frac1i-\frac1{i+1}\right)>0.
\]

All later precisions are unchanged because the prefix positive count
after both items is unchanged. Under conditional independence, the
expected gain of ordering a then b rather than b then a, given the
other labels, is

\[
 K[p_a(1-p_b)-p_b(1-p_a)]=K(p_a-p_b).
\]

An inversion (p_a<p_b) may therefore be exchanged without decreasing
expected AP. Repeatedly exchanging inversions proves the claim. Equal
probabilities can be ordered arbitrarily. Label dependence can invalidate
the conditioning argument; tied score AP also needs separate treatment.
This result is about expectations, not a claim that a stochastic realized
test ranking equals the optimal ordering.

### Theorem 2 (population Spearman on positive observations)

Condition on Y>0. Assume the outcome distribution and the predictive score
distributions are continuous, and the function q below has no ties (or
randomly break them independently). Define

\[
 q(x)=E[F_{Y\mid Y>0}(Y)\mid X=x,Y>0].
\]

For a continuously distributed score S=s(X), its population Spearman
correlation within this conditional population is

\[
 \rho_S=12E[F_{S\mid Y>0}(S) F_{Y\mid Y>0}(Y)\mid Y>0]-3
       =12E[U q(X)\mid Y>0]-3,
\]

where U=F_{S|Y>0}(S) is uniform on [0,1]. By the rearrangement inequality
the maximum expectation for the fixed marginal distributions of U and
q is attained when U and q are comonotonic. This can be seen by the
exchange identity: for u_1<u_2 and q_1>q_2, reversing the assignment
increases the product sum by (u_2-u_1)(q_1-q_2)>0. The continuous
rearrangement follows by approximating both by quantiles. Ranking by
q provides such a coupling. QED under these hypotheses.

Expected conditional magnitude and q need not have the same order in
general. For a common-shape location family with a continuous monotone
rank transform, the conditional location provides that order by
stochastic dominance. The numerical example uses such a family in
log-magnitude. For discrete dense ranks and finite random positive
sets, a different theorem would be required.

### Corollary: a single ordering can face irreducible conflict

If two parts of the population have opposite strict orderings in p and
q, the scalar score mandated by a two-objective ranking cannot simultaneously
be optimal for both (under the assumptions of the corresponding
theorems). A better estimator need not resolve this definitional conflict.
A meaningful evaluation should report the two objectives separately, and
the Pareto tradeoff, not only one aggregate. Improving representation
quality and resolving competing objectives are distinct problems.

PT001 numerically illustrates the conflict even with oracle probabilities
and conditional locations. It does not fit a model or tune a competition
score.

## 2. Prediction-objective-dependent representation complexity

Let a fixed orthogonal training design satisfy X^T X = n I,
y=X theta+epsilon with covariance sigma^2 I. The unconstrained OLS
coefficient estimator has mean theta and covariance V=(sigma^2/n) I.
For fixed orthogonal projection P, let the prediction geometry be a
positive semidefinite second-moment matrix G of independent test
feature vectors (or feature contrasts). Then the test squared
prediction risk of P theta_hat is

\[
 R_G(P) = [(I-P)\theta]^T G [(I-P)\theta]
          + \operatorname{tr}(G P V P^T).
\]

Proof: write P theta_hat-theta = -(I-P)theta + P( theta_hat-theta).
Cross term has expectation zero. For a centered random vector e,
E[e^T G e]=tr(G Cov(e)). This yields the identity and also works for
the more general unbiased estimator covariance V if P is fixed.

If the coordinates are a fixed basis in which G is diagonal, with
entries g_j≥0, V=v I and P retains a coordinate set S exactly, then

\[
 R_G(S)=\sum_{j\notin S}g_j\theta_j^2
           +v\sum_{j\in S}g_j.
\]

A fixed cardinality k optimum, *knowing theta*, is to retain the k
largest values of g_j(theta_j^2-v), by a direct exchange of included and
excluded coordinates. If the cap is "at most k", add only positive
values. Under a changed objective G, the fixed-size optimal set can
change. This is an exact result, not merely a heuristic about rare effects.

For level prediction and paired differences, G may be E[x x^T] and
E[(x-x')(x-x')^T], respectively. If test pairs share a common block
component and have independent contrast variation then the latter
second moment suppresses the common component. Thus small effects with
comparatively little relevance to absolute prediction can matter for
paired differences. PT003 demonstrates this for numerical matrices.

If two independent half-sample coefficient estimates a,b both have
mean theta and variance 2v, then E[a_j b_j]=theta_j^2; a fixed-geometry
unbiased proxy for a coordinate gain is g_j(a_j b_j-v).
The merged estimate h=(a+b)/2 has variance v; g_j(h_j^2-2v) is also
unbiased. The cross-replicate proxy is not always a better ranking
statistic: it can be noisier. Selecting P from the same noisy estimates
breaks the fixed-projection risk identity; measured predictive risk must
include that selection. The oracle rankings in PT003 know theta solely
as a diagnostic. The test geometry is also deliberately supplied to
the objective-specific methods. The theorem concerns squared prediction
risk, not AUPRC or Spearman directly.

## 3. Hierarchical sharing with a finite number of related tasks

Consider the Gaussian or second-moment normal-means model:
\(\theta_{tj}=\mu_j+\delta_{tj}\) and unbiased local observations
\(x_{tj}=\theta_{tj}+e_{tj}\), with Var(e_tj)=s_tj^2. Measurement noise
independent across tasks, independent of deviations. For a fixed
coordinate drop j. We want to estimate task t, and form a shared
reference using *other* tasks only,
\(m_{-t}=(T-1)^{-1}\sum_{u\ne t}x_u\).
This leaves the current task noise independent of its reference.

Set A_t=E[(m_{-t}-theta_t)^2]. For a fixed scalar w, combine
\(\hat\theta_t(w)=w x_t+(1-w)m_{-t}\).
Exactly,

\[
 R_t(w)=w^2s_t^2+(1-w)^2 A_t
       =(A_t+s_t^2)\left(w-\frac{A_t}{A_t+s_t^2}\right)^2
          +\frac{A_t s_t^2}{A_t+s_t^2}.
\]

The cross term is zero because current local measurement error is
independent of and centered relative to the reference error.
Therefore w*=A_t/(A_t+s_t²) uniquely minimizes risk when their sum is
positive. The minimum cannot exceed either individual estimator's
risk (take w=0 or 1). If both variances vanish all weights tie.
These claims do not hold unconditionally for arbitrary data-adaptive
estimated w.

**Important finite-task correction:** when task deviations are iid with
variance tau² and the reference itself is estimated from T-1 tasks,

\[
 A_t=\tau^2\left(1+\frac1{T-1}\right)
     +\frac{\sum_{u\ne t}s_u^2}{(T-1)^2}.
\]

The estimated reference has error, even when tau=0. The simpler
known-mean weight tau²/(tau²+s_t²) would over-shrink if used here.
For T=5 and equal local error, fully invariant truth (tau=0) has
w*=1/5, yielding exactly the mean of all tasks. For genuinely variable
effects tau becomes large and w approaches one.

With correlated task deviations of covariance C, define a_t with
component 1 at task t and -1/(T-1) elsewhere. Then
A_t=a_t^T C a_t+sum(other s_u²)/(T-1)², from variance of the linear
contrast. With strong covariance structure, a global shared mean
is not necessarily the best reference; the theorem is optimal only
within this chosen two-estimator family.

### Learning the sharing strength with replicates

For two independent measurements a_t,b_t of the same local coefficient,
each variance 2s_t², their mean has variance s_t² and
E[(a_t-b_t)^2/4]=s_t². For iid task deviations, the usual across-task
sample variance of x_t estimates tau² + mean_t s_t² even when the
noise variances differ. Proof: with H=I-11^T/T,
E[x^T H x]=tr(H Cov(x)) because H mu1=0. Divide by T-1.
For correlated task deviations the tau contribution is tr(H C)/(T-1),
not simply the diagonal variance. Subtract the noise estimate and
truncate at zero to form a plug-in estimate; truncation biases this
estimate. Pool variance evidence across feature strata when defensible,
preferably leaving out the coordinate to which the estimated penalty
will be applied. With few tasks, a per-coordinate variance estimate
can be noisy; a systematically wrong stratum can also degrade prediction.
PT002 compares them, including a scrambled-stratum negative control.

### Combining independently estimated candidate models

Let f_0,f_1 be candidate predictors chosen on training data; define
d=f_1-f_0. For independent validation vector v with E[v|theta]=theta,
the true-risk minimizing interpolation alpha in [0,1] along this fixed
segment satisfies

\[
 \alpha^*=\operatorname{clip}_{[0,1]}
   \frac{d^T(\theta-f_0)}{d^T d}.
\]

Replacing theta by v gives an empirical validation minimizer.
The pre-clipping numerator is unbiased for the true numerator conditional
on fixed candidates and theta; the clipped ratio is not generally
unbiased. A validation-fitted alpha needs independent test assessment.
PT002's fresh extension tests global and leave-coordinate-out block
mixing between two different variance-sharing estimators. It does not
prove an adaptive risk guarantee.

## 4. Independent replicate evidence measures risk, not magic label improvement

For fixed f, independent centered replicate label errors with common
mean m(X),

\[
 E[(Y_1-f(X))(Y_2-f(X))\mid X]=(m(X)-f(X))^2.
\]

With conditional correlated errors an extra covariance term appears.
Also, writing \(\bar Y=(Y_1+Y_2)/2\), an exact identity is

\[
 (Y_1-f)(Y_2-f)
 =(\bar Y-f)^2-\tfrac14(Y_1-Y_2)^2.
\]

For two fixed candidates on identical rows, the second term is candidate
independent and cancels when comparing losses. Therefore replicate noise
subtraction gives an unbiased *absolute* risk estimate under independence,
but cannot change rankings of fixed models evaluated on the same points.
Replicate differences can inform a noise model or support uncertainty,
not remove a shared systematic error. The observed label variance
from repetitions is not always intrinsic outcome variance.

For binary presence in two conditionally independent, identically
distributed repeats with P(Y=0|X)=z(X), the probability of at least one
positive is 1-z(X)^2. If the replicates share a latent variable and
are conditionally dependent given X alone, that formula need not hold.
Observed zero is not a direct identification of a latent structural zero.

## 5. Independent blocks and credible claims of improvement

Assume B independent blocks, each of m observations of a fixed paired
loss contrast D, with common variance v and within-block covariance c.
Expanding variance of the average yields

\[
 \operatorname{Var}(\bar D)
   =\frac{Bm v+Bm(m-1)c}{(Bm)^2}
   =\frac{v[1+(m-1)\rho]}{Bm},\qquad \rho=c/v.
\]

Thus the effective independent sample count for the mean is
Bm/[1+(m-1)rho] under this exchangeable covariance model. This is
a variance identity, not a universal effective sample-size formula for
metrics or all spatial distributions. With equal-size independent
Gaussian blocks, the t test based on B block means is exact for a
single prespecified paired mean difference. Testing many adaptive
alternatives requires additional care; it does not create a formal
universal model-selection guarantee.

PT004 tests a single Gaussian contrast under block correlation and verifies
the replicate risk identities. Evidence that survives independent blocks
is a stronger basis for particularization than pointwise significance
that confuses redundant observations with sample size.

## Formalization status

- `verify_identities.py` checks five rational algebra identities exactly
  with SymPy; `formal_checks.json` records all zero residuals.
- AP ordering also exhaustively verified for 12 independent sets of five
  Bernoulli probabilities, all permutations and all binary label vectors
  (not a proof for arbitrary n; the adjacent swap proof above supplies it).
- `FormalIdentities.lean` contains theorem statements and proof drafts of
  the deterministic algebra, nonnegative swap gain and interpolation
  lower bound. Lean/Mathlib is not installed in this environment; these
  drafts have NOT been compiled. They do not formalize the full probability
  or population Spearman argument.
- All statistical results depend on the stated assumptions. No
  proof of universal generalization, discovery of unknown mechanisms,
  or competition performance is claimed.
