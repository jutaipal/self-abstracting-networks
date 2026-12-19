# When do weak particulars deserve one shared rule?

## The cost of a distinction

Suppose an independent discovery step has fixed $m$ orthonormal
directions. In this coordinate system let the true residual be $b$
and its estimate be $Z=b+e$ with zero mean noise of covariance $tI$.
Write $P$ for a fixed orthogonal projection onto a simpler, $d$ dimensional
model. Write $E=\|b\|^2$ and $H=\|(I-P)b\|^2$.

Discarding everything costs $E$. Keeping everything costs $mt$.
The expected squared error of $PZ$ is $H+dt$, because the lost signal
and retained noise are orthogonal and $\mathrm{tr}(P)=d$. The simpler
model beats both endpoints exactly when

$$
E-H>dt \quad\text{and}\quad H<(m-d)t.
$$

The retained signal must pay for the directions we estimate, and
the discarded signal must be smaller than the noise we avoid. For
a single extra orthogonal contrast the price is $t$. For unequal
noise covariance $V$, the price of a fixed additional unit direction
$u$ is $u^T V u$. This follows from the same trace calculation.

If $m$ effects have the same coefficient $x$, each can fall below
the individual risk threshold while the common direction clears it.

$$
t/m < x^2 < t.
$$

In this window the single pooled coefficient has lower expected
prediction error than both deletion and separate estimation. This
is a statement about risk for a known group. Discovering the group
from noisy data carries an additional cost. There is no assertion
that these DREAM features have equal coefficients or isotropic noise.

For a group split into two weighted children of masses $w,v$ and
means $x,y$, the reduction in squared bias is
$wv(x-y)^2/(w+v)$. This follows by expanding their weighted variance.
In the ideal experiment, a split earns its extra degree of freedom
exactly when this quantity exceeds the noise price. This gives a
precise goal for recursive abstraction.

## Soft retention under any joint distribution

For fixed prediction $p$, tail $T$ and outcome $Y$, set
$c=\mathbb E[(Y-p)T]$, $q=\mathbb E[T^2]>0$. The change in risk from
adding $aT$ is $D(a)=qa^2-2ca$. Completing the square gives
$D(a)-D(c/q)=q(a-c/q)^2$. If $0<2c<q$, adding the tail in full
hurts but every weight $0<a<2c/q$ helps. No Gaussian or orthogonality
assumption is needed. The experiment estimates $c/q$ on separate
rows and clips it to the unit interval. Under squared error an
observed gain for the sum does not show that every constituent helps.

## A cross-replicate estimate of reliability

Let $X$ be the row of raw corrections, $r=Y-p$ and $U$ a fixed map
determined by discovery and an independent pilot metric. In each
of $k$ disjoint blocks compute a vector $z_i$ of sample averages of
$r X U$ within a chosen subspace. Under independent identically
distributed sampling, conditional on the pilot, their expectations
are the same vector $\theta$. Write $S=\sum_i\|z_i\|^2$ and
$B=\|\sum_i z_i\|^2$. Then

$$
C=\frac{B-S}{k(k-1)},\qquad
N=\frac{kS-B}{k^2(k-1)},\qquad
C+N=\|\bar z\|^2.
$$

The first quantity averages cross-block inner products. By independence
its expectation is $\|\theta\|^2$. The second estimates the noise
energy of the mean by the usual sample variance divided by $k$.
Correlation within a block's vector is allowed. Negative estimates
of signal are recorded. Use $\max(0,C)/(C+N)$ as a multiplier and
zero if the denominator vanishes.

This ratio is a plug-in estimate. The same observations supply its
numerator and the fitted mean. Unbiasedness of the cross product
does not imply unbiasedness of the fitted rule. The pilot Gram matrix
also approximates the population metric. In a misspecified metric,
the cross products still estimate moment energy, which can differ
from squared prediction signal. The fresh evaluation tests the
complete procedure. Shuffling the order within families preserves
the root subspace and tests the value of the finer distinctions.

## Verification scope

[verify_math.py](verify_math.py) checks seven scalar identities or
implications over the reals by testing whether their negations are
satisfiable in Z3. [test_blocks.py](test_blocks.py) checks numerical
linear algebra and replay. The probabilistic arguments and the
sampling assumptions above are separate from the solver checks.
