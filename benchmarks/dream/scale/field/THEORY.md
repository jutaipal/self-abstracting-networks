# When can many interactions become a few shared rules?

Suppose an earlier predictor exposes a vector of contributions $x$.
Its sum may already predict well. A second stage can ask whether
particular combinations of contributions explain the remaining errors.

## An exact change of coordinates

Fix a fitted symmetric quadratic $q(x)=x^T Bx$. Keep all other fitted
terms unchanged. Write $x=\mu+Lz$, where $LL^T$ is the positive definite
covariance of $x$. Diagonalise $L^T B L=U\Lambda U^T$ and write $w_j$
for column $j$ of $L^{-T}U$. Then

$$
q(x)=2\mu^T Bx-\mu^T B\mu+\operatorname{tr}(B LL^T)
  +\sum_j\lambda_j\left[(w_j^T(x-\mu))^2-1\right].
$$

Substitute $x-\mu=Lz$ and expand. This identity holds pointwise, even
for skewed data. Each signed square represents an entire matrix of
pair interactions. Dropping a square removes a coordinated pattern
of coefficients in one step. Retaining the linear and constant terms
protects the original mean and the gradient at the centre.

A change of units, or any invertible linear reparameterisation with
the corresponding transformation of $B$, rotates the whitened coordinates.
Indeed if $x'=Tx$, then $L'^{-1}TL$ is orthogonal. This makes the signed
spectrum intrinsic to the **fixed quadratic and covariance**. Refitting
a ridge model in different coordinates can change that quadratic.
In particular a square of the total score can also occur in the calibration
basis. Our split is a property of the fitted representation. It cannot
identify a unique set of biological mechanisms.

## Optimality under a Gaussian reference

Let $z$ be standard normal. For symmetric $D$, rotate into its eigenbasis.
The squared coordinates are independent with mean one and variance two.
Thus the variance of $z^T Dz$ is $2\|D\|_F^2$. Centred squares
are orthogonal to constants and linear functions by symmetry.

For a rank-$r$ replacement $A$ of $M=L^T B L$ with its mean corrected,
the squared prediction discrepancy is therefore $2\|M-A\|_F^2$ in
expectation. If $P$ projects onto the columns of $A$, then

$$
\|M-A\|_F^2 \ge \|(I-P)M\|_F^2
 = \sum_j \lambda_j^2(1-\|Pu_j\|^2)
 \ge \sum_{j>r}\lambda_j^2
$$

when ordered by descending absolute eigenvalue. The last step uses
weights in $[0,1]$ summing to at most $r$. Retaining the first $r$
signed squares attains both bounds. This is a weighted low-rank
approximation argument. It does not require positive curvature.

## Why throwing information away can improve prediction

Write the full fitted prediction as $p_r+d$, where $d$ is the discarded
tail. Under **any** test distribution with finite squared losses,

$$
R(p_r)-R(p_r+d)=2\mathbb E[(Y-p_r)d]-\mathbb E[d^2].
$$

Simply expand the two squares. The tail earns its place only when
its alignment with the remaining residual exceeds half its own energy.
An additional signal can be directionally right and still hurt if it
is overestimated. This is a prediction criterion distinct from the
Gaussian approximation criterion. In this experiment the rank was
chosen on validation loss. The recorded energy fractions describe
the Gaussian reference only. Rare observations can have large fourth
moments. A direct test on such observations is especially valuable.

## A competing explanation for interactions

Let $f$ be a scalar score and $g(f)$ its calibrated response. For a
small latent correction $h(x)$, a Taylor expansion gives

$$
g(f+h)=g(f)+g'(f)h+e,\qquad |e|\le\tfrac12\sup|g''|\,h^2
$$

where the bound assumes a twice differentiable link on the interval.
One shared slope can gate every feature. If $g$ is quadratic and both
$f$ and $h$ are affine in the features, the cross term has a symmetric
matrix of rank at most two, since its range lies in the span of their
two coefficient vectors. Low rank can therefore arise from a common
response curve alone. The implemented spline has knots and uses a
unit-width secant, so the smooth error bound is motivation only.

The algebra test integrates Gaussian fourth moments exactly using
three points per axis. It also tests invariance under a change of
coordinates and full replay on shifted, skewed samples.
