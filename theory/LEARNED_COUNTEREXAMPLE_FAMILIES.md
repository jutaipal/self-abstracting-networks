# Learning the language of collective counterexamples

Follow-up to COLLECTIVE_COUNTEREXAMPLES.md, 17 December 2026.
Analytical theorem. Remove supplied variant pairings and supplied
group assignments of earlier contexts in a restricted latent model.
The number of shared rules need not be supplied. This is not a
general autonomous representation-learning or optimization theorem.

## Model

There are 2m observed variant identities i, J earlier contexts (J fixed),
and an unknown partition g of contexts into K nonempty groups. Neither
K nor g is given. Each group has an independent latent sign vector:
S_(i,k) are iid Rademacher across variants and groups. Each context has
an unknown baseline b_j and unknown orientation e_j in {-1,+1}.

    W_(i,j) = b_j + rho*e_j*S_(i,g(j)) + H_(i,j).

The common positive amplitude rho=m^(-a) is supplied, 0<a<1/4.
All noises are iid N(0,1). No individual sign or grouping of variants
is supplied. The unknown baseline is allowed to be arbitrarily large.
Split variants into two disjoint halves I and II of size m, chosen
independently of observations.

A new context measured on II has

    Y_i = b + d*e*S_(i,k*) + G_i

for an unknown previously represented group k* and sign e, or has
zero correction (null), or a private independent Rademacher sign
vector (private). d=m^(-c), c>0; all new noise independent.
Prior amplitudes, true shared sign model, and iid variant observations
are assumptions. No motif position or arbitrary group membership
recovery is claimed. The model learns patterns over observed variant
identities, not sequence-to-feature mappings for new identities.

## Theorem 1: discover the unknown partition and relative orientations

On half I center each context by its sample mean; compute empirical
cross-covariance C_(j,l) with denominator m, for j != l.
Connect j,l iff |C_(j,l)|>rho^2/2 and label the edge with sign(C).

With probability tending to one this graph is exactly the disjoint
union of complete graphs of true groups and each retained label is
e_j*e_l. Hence connected components recover K and g up to permutation.
Choose any representative per component; the edge labels relative to
it recover all orientations up to a group-wide sign.

Proof. Write V_(i,j)=W_(i,j)-b_j. Off-diagonal population covariance
is rho^2 e_j e_l for a shared group, zero for different groups.
The fourth moments of V are uniformly bounded (rho<=1). By
Cauchy-Schwarz, Var(V_j V_l) is uniformly bounded, so the raw empirical
cross moment differs from its expectation by O_P(m^(-1/2)).
The sample-centering correction is bar V_j*bar V_l=O_P(1/m).
Since sqrt(m)*rho^2=m^(1/2-2a) -> infinity, the error divided by
rho^2 tends to zero. Union bound over fixed J proves uniform
separation and the asserted graph recovery. This is ordinary
covariance clustering under a separated block model. It does not
establish the same threshold for growing J, heterogeneous unknown
amplitudes, correlated latent rules, or non-Gaussian systematic noise.

## Theorem 2: new context discovery with an unknown assignment

On half II, for each recovered group form the template by averaging
its W columns after multiplying by the relative orientations, then
subtracting its mean over II. Call the resulting vector t_k. Test
the new context with

    T_k = t_k^T Y / ||t_k||,

omitting zero templates. Under the pure null, conditional on all W,
each T_k is exactly N(0,1): t_k is centered, so the unknown baseline
b cancels. This statement holds even if the grouping step fails.
A two-sided Bonferroni threshold z_(1-alpha/(2*J)) gives FWER<=alpha
for any alpha in (0,1). One could use recovered K instead of J
conditional on W; we use J to simplify asymptotic assignment bounds.
Tests can overlap and need not be independent.

On the event of correct grouping (probability ->1), condition on
half I. On II, before centering, the template for group k has the law

    const + rho*e_rep*S_k + N_k,

where independent N_(i,k)~N(0,1/r_k), r_k is the number of contexts
in group k. Half I is independent of half II, so the signs and noises
there have their original law. By the law of large numbers,

    ||t_k||^2/m = rho^2+1/r_k+o_P(1).

For the correct group, with sign oriented to its representative,

    t_k^T S_k/m = rho*e_rep + O_P(m^(-1/2)).

This follows from sample variance of iid signs and independent Gaussian
cross moment; subtracting sample means changes the latter by O_P(1/m).
For k != k*, t_k is independent of the new sign vector S_(k*) on II;
conditional on t_k, t_k^T S_(k*)/||t_k|| has mean zero and variance one.
The same holds for every k in the private case on the correct grouping
event. Thus the means of incorrect standardized tests are O_P(d), while
the correct test mean has absolute magnitude asymptotic to

    d*rho*sqrt(m*r_(k*)).

If c+a<1/2, this tends to infinity. For fixed J and alpha, the true
group passes with probability ->1 and the largest absolute test
identifies it with probability ->1. For private signs, conditional on
W, every template score mean is sub-Gaussian with parameter d; each
score (signal plus independent unit Gaussian) is sub-Gaussian with
parameter sqrt(1+d^2). This statement actually holds on any grouping,
since the private vector is independent of all earlier measurements.
Hence a threshold sqrt(2(1+d_max^2)*log(2J/alpha)) controls false
shared declarations also for an independent private vector with
0<=d<=d_max, without declaring the private mechanism absent.
Alternatively, as d->0 the marginal score laws approach N(0,1)
and the fixed-J Gaussian Bonferroni test has asymptotic FWER <=alpha
for a private new context. These are not null tests of arbitrary
incorrect assignments for arbitrary nonzero means; assignment
consistency in the shared model follows from the score separation.

If one wants all wrong templates rejected with probability tending
to one, take alpha=m^(-q) for fixed q>0 and a sub-Gaussian threshold
as above. The correct mean grows polynomially and exceeds the
O(sqrt(log m)) threshold; wrong means are O_P(d), with Gaussian
noise O_P(1), so no wrong template passes with probability ->1.
Unknown orientation of the new context is estimated by the sign of
the winning score, relative to the representative.

## Theorem 3: strict separation from an unguided context learner

If c>1/4, then m*d^4 ->0. Even at b=0, the previous exact
likelihood-ratio bound with kappa=0 shows that a learner using only Y
cannot reliably distinguish an iid signed correction from pure noise
at controlled false-positive probability. An unknown baseline cannot
improve the lower bound, since it includes b=0. The mixture lower
bound does not assert impossibility for every fixed sign vector.

For 0<a<1/4, the interval

    1/4 < c < 1/2-a

is nonempty. In this regime the unknown grouping is recovered from
earlier data, the new-context assignment is recovered and its
correction detected using the learned representation, but its
unguided new-context vector is asymptotically undetectable.
For example a=1/8, c=5/16: m*rho^4=m^(1/2) -> infinity,
m*d^4=m^(-1/4) ->0, m*rho^2*d^2=m^(1/8) -> infinity.
The detection term grows slowly in this example; finite sample
power is not implied at modest m.

This is a strict separation from the context-local experiment, not
from a joint learner with access to all W,Y. It does not contradict
the joint lower bound in COLLECTIVE_COUNTEREXAMPLES.md. The joint
experiment has more information about the latent signs. Neither
statistical construction establishes a runtime advantage over joint
factorization or Bayesian methods.

## Repeated discovery and limits

The learned templates form a candidate vocabulary with an inferred
size K. One may add new, independently confirmed contexts to the
appropriate group, preserving the group template and unresolved
private residuals. If their true signed loadings are known, the
optimal linear combination increases squared prior evidence strength
by the sum of squared loadings, as in the preceding theorem.
If loadings are estimated or sharing is misassigned, this monotone
gain is NOT guaranteed. This is a one-step theorem and does not yet
prove repeated learning with uncertain loadings, overlapping latent
groups, or convergence of a revisable neural graph.

Next: unknown heterogeneous loadings and overlapping rules, test
conditional counterexamples to learned grouping, and prove a
prediction/description-length oracle inequality for a reversible
sequence of merges and splits. Use an independent evaluation
design, allow private effects and contrast against joint low-rank
and hierarchical shrinkage. The current theorem offers a concrete
separation where the learner itself identifies a useful abstraction,
but the latent model class remains supplied.

This proof is analytical. Deterministic covariance-gap and scaling
certificates can be checked separately in Lean.
