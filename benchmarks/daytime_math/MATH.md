# Mathematical notes: supported abstraction, correction and reversible edits

All statements here concern generic numerical regression. The exact statements
are separated from heuristics and empirical claims.

## 1. When a lower-dimensional representation increases statistical power

Let training design \(X\in\mathbb{R}^{n\times d}\) have fixed orthogonal
columns with \(X^TX=nI_d\), training labels \(y=X\theta+\epsilon\), and
independent mean-zero noise with covariance \(\sigma^2 I_n\). Test feature
vectors have second moment \(I_d\). Define prediction risk against the
noise-free independent test outcome. Assume the candidate representation is a
**fixed** orthogonal projection \(P\) of rank \(r\), independent of training
noise. Then

\[
 \hat\theta=\theta+n^{-1}X^T\epsilon,\qquad
 \hat\theta_P=P\hat\theta,\qquad
 R(P)=\|(I-P)\theta\|^2+\frac{\sigma^2 r}{n}.
\]

**Proof.** OLS constrained to range(P) minimizes
\(n\|b-\hat\theta\|^2\) over that subspace, giving \(P\hat\theta\).
Because test second moment is identity, conditional risk is
\(\|P\hat\theta-\theta\|^2\).
The bias vector \(-(I-P)\theta\) is orthogonal to the estimation error
\(P X^T\epsilon/n\). The latter has covariance \(\sigma^2P/n\);
take the trace. Unconstrained risk is \(\sigma^2 d/n\). QED.

Therefore the general rule beats unrestricted learning when

\[
 \|(I-P)\theta\|^2 < \frac{\sigma^2(d-r)}{n}.
\]

This separates representational error from sampling variation. At a finite
sample size, a slightly misspecified abstraction can predict better than an
unrestricted model. It need not be literally true in every detail.

If a unit vector \(v\) is orthogonal to range(P), admitting one **fixed**
private direction gives \(P'=P+vv^T\) and exact risk change

\[
 R(P)-R(P')=(v^T\theta)^2-\sigma^2/n.
\]

A real private mechanism therefore may improve the lower-dimensional model
long before a completely unrestricted model becomes preferable. Both the
general shared rule and adequately supported private directions can coexist.

**Critical qualification.** If \(P\) or \(v\) is selected using noisy fitted
coefficients from the same sample, this is not a fixed projection and the
simple trace formula for estimation error no longer follows. Searching many
directions and retaining the noisy maximum creates selection bias. A fresh
validation sample, a correctly accounted prior, or a selection-adjusted
analysis is necessary. For correlated features, nonorthogonal designs,
regularization and nested learned representations, the formula is not
a general theorem. One may analyze a fixed whitened linear feature space,
but neither arbitrary whitening nor learned nonlinear structure is free.

### Numerical check (CPT010)

\(d=40,r=5,n=80,\sigma=2\) gives variance 0.05 per fixed coefficient.
Fixed general model risk is 0.25 plus omitted signal energy, fixed
general-plus-one-correct-private risk 0.30, unrestricted risk 2.00.
The break-even private amplitude is \(\sqrt{.05}\approx .224\);
unrestricted learning only beats the pooled model when total omitted
energy exceeds 1.75 (a single amplitude above 1.323). The interval between
these thresholds shows the benefit of supported particulars without
abandoning the generalization.

The simulation draws the exact Gaussian OLS estimator distribution for
50,000 replicates (no fitted source geometry). At amplitude zero, mean
risk 0.252 for the shared subspace, 0.302 when adding one fixed irrelevant
direction, but 0.544 when choosing the largest noisy coefficient among
35 possible residual directions. At amplitude .5, known-private risk
0.302; selecting the largest observed direction gives 0.587, above
0.502 for ignoring the residual. These are demonstrations of selection
cost, not evidence of algorithmic discovery. See projection_results.

## 2. An exact coordinated edit identity

For centered raw feature vector \(x\), a learned membership/projection
matrix \(A\), latent vector \(z=A^Tx\) and scalar model

\[
 f(z)=c+b^Tz+z^TQz,\qquad Q=Q^T,
\]

a structural edit \(A\to A+D\) changes the latent vector by
\(\delta=D^Tx\). With fitted coefficients held fixed, expansion gives

\[
 d(x):=f(z+\delta)-f(z)
 =\delta^T(b+2Qz)+\delta^TQ\delta.
\]

For a membership swap within group j, \(\delta\) has only component j:
\(\delta_j=x_{\rm in}-x_{\rm out}\). Hence

\[
 d(x)=g_j(x)\delta_j+Q_{jj}\delta_j^2,
 \qquad g_j=b_j+2(Qz)_j.
\]

If groups j and k both change, their combined prediction change is
the sum of their separate changes **plus** \(2Q_{jk}\delta_j\delta_k\).
That last term is the extra nonlinear effect of the coordinated edit.
It is the term that evaluating separate moves alone can miss. It does
not prove that every joint move has a benefit.

Let \(r_i=y_i-f(z_i)\). The exact training squared-loss reduction of
the frozen-coefficient edit is

\[
 \Delta L=2\sum_i r_i d_i-\sum_i d_i^2.
\]

No fit of the proposed model is needed for this score. This mathematical
identity is **not** the refitted model's loss reduction. CPT007 uses it only
to rank candidates, then refits the best proposals and accepts an edit using
an independent validation split per round.

Alternative score: let \(H\) be the old full-rank design including intercept,
and \(M=I-HH^+\) the orthogonal residual projector (valid with pseudoinverse).
For an *unregularized*, fixed-design least-squares problem, the exact gain
from adding one arbitrary extra column d to H is

\[
 \frac{(y^T M d)^2}{d^T M d},\qquad d^TMd>0.
\]

This follows by regressing residual \(My\) on \(Md\) and substituting
the one-dimensional least-squares solution. It is not the result for
replacing H or a ridge fit; the projected proposal variant uses it as a
heuristic. Numerical identities checked in residual_repair.py.

### Reversibility, and a proposed soft edit

A change of representation by itself neither adds information nor needs
to change the computed function: in the new representation keep the
explicit correction \(-d(x)\). This exactly recovers the old prediction.
Equivalently,

\[
 f_\alpha=f(z)+\alpha d(x)=f(z+\delta)-(1-\alpha)d(x).
\]

For fixed candidates choose a training-only least-squares interpolation
\(\alpha^*=\operatorname{clip}_{[0,1]}(r^Td/(d^Td))\) when d is nonzero.
This is an algebraic path from old to new function, with no forced
unsupported intermediate prediction. A validated full edit can remove the
correction; a rejected edit can restore the previous structure. Keeping the
correction may cost extra parameters or storage, so exact reversibility
alone is not representational compression. A continuous path between
functions does not prove movement between all nonconvex optima or a
shortcut to global optimization. This soft-edit variant is a mathematical
proposal, **not yet tested** in the listed experiments.

## 3. Compact fixed-state moment representation of the score

Substitute \(d_i=g_i\delta_i+q\delta_i^2\) (q=Qjj) into the gain:

\[
 \Delta L=\sum_i \left[
 2r_i g_i\delta_i+(2q r_i-g_i^2)\delta_i^2
 -2q g_i\delta_i^3-q^2\delta_i^4\right].
\]

The four weighted power moments are additive across observations. Let
\(a_i\) be an incoming column and \(o_i\) an outgoing column. For k≤4,

\[
 S_k(w;a,o)=\sum_i w_i(a_i-o_i)^k
 =\sum_{\ell=0}^k {k\choose\ell}(-1)^{k-\ell}
   \sum_i w_i a_i^\ell o_i^{k-\ell}.
\]

This factorization computes pair scores from weighted marginal and
rectangular cross-moment matrices between incoming and outgoing features.
It avoids materializing a row-by-swap matrix of prediction changes.
For one fixed state, all four weighted summaries can be **added across
batches** (assuming identical centering, model and coefficients).
Thus a small representation of the evidence can be retained after
discarding individual observations. Their size still grows with candidate
pairs; it is not a general lower-dimensional sufficient statistic for
arbitrary future edits. New coefficients or new representation generally
change the weights r and g: old summaries cannot simply be reused unchanged.
Unbounded memorization of all moments is not a solution. The numerical
factorization works for real and centered binary columns alike.

CPT008 confirms exact agreement to floating-point precision on tested
matrices, and measures candidate array sizes and CPU timings.
It is not a mathematical subquadratic algorithm in the number of
possible pairs; it primarily lowers working memory.

## 4. Why a prior population scale prevents unstable coefficients

For a ridge estimator of centered features F, let penalties be applied on
standardized coefficients \(s_j\beta_j\). The original-scale objective is

\[
 J(\beta)=\|y_c-F_c\beta\|^2+\lambda\sum_j s_j^2\beta_j^2.
\]

Since \(J(\hat\beta)\le J(0)=\|y_c\|^2\), one obtains

\[
 |\hat\beta_j|\le \frac{\|y_c\|}{\sqrt\lambda\,s_j}.
\]

If \(s_j\) is only the present sample standard deviation, it can be tiny
on a small batch; then this bound says very little. Lower-bounding by a
reliable previous independent reference scale gives a finite original-unit
coefficient bound wherever that reference is positive. This explains
the stabilization from CPT004. It does not imply that every resulting
coefficient is accurately estimated or that previous scales are appropriate
under arbitrary distribution shift.

## 5. Independent validation of a proposed edit

For two fixed functions f and g chosen on training observations, and
fresh validation data with mean-zero noise conditional on x,

\[
 E[(Y-f(X))^2-(Y-g(X))^2]
 =E[(m(X)-f(X))^2-(m(X)-g(X))^2],
\]

where m is the conditional mean. The noise terms cancel in expectation.
This paired comparison is directly aligned with prediction rather than
fitted loss. A one-standard-error rule is only a heuristic and repeated
validation-based candidate choices can inflate false acceptances.
This result justifies genuinely independent validation, not a universal
significance threshold.
