# Nonlinear compositional transfer and unsupported higher-order effects

17 December 2026. Follow-up to COMPOSITIONAL_TRANSFER.md. We move from
additive two-factor contexts to binary TF availability and unknown
active interactions. The candidate Boolean polynomial language is
supplied; the active coefficients and interaction support are unknown.
This is not a result for arbitrary nonlinear regulatory functions.

## 1. Exact identifiable composition: Boolean Möbius inversion

Let K binary TF indicators be represented by a set S of active TFs.
For a vector-valued response (e.g. residual sequence coefficients) write

    f(S) = sum_{A subset S, |A|<=p} theta_A.

The monomial indexed by A is the AND of those indicators. Assume all
source combinations with at most p active TFs are observed without
noise. Then every degree-at-most-p function is uniquely determined.

Proof: on any source set A, f(A)=sum_{B subset A} theta_B.
In ascending cardinality, solve theta_A=f(A)-sum_{B proper subset A}
theta_B. Equivalently

    theta_A = sum_{B subset A} (-1)^(|A|-|B|) f(B).

The inversion follows by exchanging the two finite sums: for a fixed
C subset A, the coefficient of theta_C is (1-1)^(|A|-|C|),
equal to one for C=A and zero otherwise. Thus this statement does
not require knowing which monomials have nonzero coefficients.

The condition on the degree is essential. For any T with |T|>p,
adding v times the indicator T subset S leaves every source observation
unchanged, but alters any target containing T by v. No learner can
distinguish the two laws from those source combinations, even with
unlimited data and compute there. If v is unrestricted, worst-case
squared prediction error is unbounded. With two equally likely truths
differing by v, average squared error is at least ||v||²/4 on an
affected target, by completing the square. This applies equally to
an independently learned representation if its source information
has the same law under both truths. It is not evidence that the
degree-p law is correct merely because it fits every source vertex.

General design criterion: let X be the source monomial design and
z the target monomial row for the supplied language. The target is
identified iff z is in the row span of X. If in the row span, take
the corresponding linear combination of source responses. Otherwise
a null-space vector v with z v != 0 gives two indistinguishable
coefficient choices. This is the linear estimability criterion,
not a new information principle.

## 2. Degree-two example and noise amplification

With f of degree at most 2 and k=|S|>=2, substitution gives

    f(S) = sum_{i<j in S} f({i,j})
           -(k-2) sum_{i in S} f({i})
           + ((k-1)(k-2)/2) f(empty).

For k=2 this is the measured pair. For k=3 it is the familiar
three-way inclusion-exclusion contrast. Pair effects share their
singleton and baseline evidence; treating their estimates as
independent is incorrect.

Suppose each measured source vertex is an independent vector
observation with covariance sigma² I_d. The unique linear unbiased
extrapolation using the saturated low-order design has covariance
sigma² V_k I_d, where

    V_k = choose(k,2) + k*(k-2)^2 + [choose(k-1,2)]^2.

The formula follows by summing squared vertex weights, not squared
Möbius coefficients as if their estimation errors were independent.
V_3=7, V_4=31, V_6=211. The variance can grow rapidly with the
number of coactive TFs; exact identifiability is not low sample error.

If an independently learned orthonormal rank-r basis U is imposed
on the entire target, projected prediction has excess risk

    q + r*sigma²*V_k,

where q=||(I-UU^T)f(S)||². Full prediction has risk d*sigma²*V_k.
Sharing is beneficial iff q<(d-r)*sigma²*V_k. This is exact for
the specified unbiased source-vertex extrapolation and fixed
independent U, not for arbitrary estimated or shrinkage models.
With different banks for main and pair effects, noise covariance
cross terms and projections must be accounted for explicitly.
Repeating vertices reduces sigma²; more source combinations can
reduce variance through an overdetermined fit.

## 3. Independently confirm an unknown pair interaction

For a fixed pair i,j, use a fresh source split with independent
vertex means W, and form

    D_ij=W({i,j})-W({i})-W({j})+W(empty).

Under degree-two truth E[D_ij]=theta_ij and Cov(D_ij)=4 sigma² I.
Under the null theta_ij=0, for any orthonormal rank-r template U
chosen independently of this split,

    ||U^T D_ij||²/(4 sigma²) ~ chi-square(r).

Different pairs are correlated because vertices are shared. A
union bound over M predetermined pair/template tests still gives
familywise error <=alpha. One sufficient threshold (Laurent-Massart
central chi-square bound) is

    r + 2 sqrt(r log(M/alpha)) + 2 log(M/alpha).

Under a nonzero effect the same statistic is noncentral chi-square
with noncentrality ||U^T theta_ij||²/(4 sigma²). Thus retaining
aligned signal while reducing noise degrees of freedom can improve
power; a wrong bank may entirely miss a genuine interaction. The
complementary evidence should remain available for additional
independent tests. A projected null rejection proves the interaction
is nonzero, not that the template is its complete representation.
Using the same data to select the template and then applying this
null distribution without correction is invalid.

For unequal independent vertex variances the contrast variance is
their sum; correlated observations need the full covariance. This
is a test of the statistical interaction at the supplied TF labels,
not proof of direct physical TF binding or causality.

## 4. Consequences for self-abstraction

A compact reusable rule can transfer to unseen combinations under
a justified composition law, but many high-order effects are exactly
invisible on low-order experiments. Abstraction may reduce estimation
noise and allow simultaneous detection of weak pair effects; it cannot
supply unobserved independent higher-order information. The challenge
is to learn when a composition law and a learned representation are
valid, retain old supported computations, and revise them when
independent counterexamples arrive. Strong joint polynomial, kernel
or hierarchical models can exploit the same structure.

The companion experiment compares frozen, wholesale and partial
feature revision, conventional covariance shrinkage and joint ridge
with the same observed low-order contexts; an independent confirmation
split tests pair effects. It includes an unsupported private triple
whose source distribution is identical to the corresponding no-triple
model. This tests a nonlinear (degree-two) supplied language, not
discovery of an unrestricted grammar or raw sequence motifs.
The statistical claims above are analytical. Lean certificates
cover low-order identities, indistinguishability risk and scalar
variance/risk comparisons, not the full probability theorem.
