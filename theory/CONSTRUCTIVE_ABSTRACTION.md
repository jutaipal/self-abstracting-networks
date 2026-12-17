# Constructive discovery of amortised shared rules

17 December 2026. Follow-up to AMORTISED_ABSTRACTION.md.
We seek a computationally accessible *proposal* for a coordinated
edit, not merely an existence proof of a beneficial endpoint. This is
a restricted rank-one, squared-risk result with an explicit description
cost. It allows arbitrary overlapping uses of a shared rule across
contexts; it does not recover arbitrary overlapping latent components.

## 1. Optimising one additional reusable direction

Let x_j in R^d be the residual coefficient vector of context j, with
context weights absorbed into x_j (the cost per coefficient is fixed).
These are population vectors in whitened coordinates, or independent
estimates of them; they are not raw neural examples. For a unit template
u, fitting a coefficient in context j reduces weighted population risk
by (u^T x_j)^2. Charge lambda>0 per context use and a fixed setup cost
c>=0 per new direction (c=lambda L in the previous note). The net benefit
of the best nonempty bundle using u is bounded above by

    F(u)-c,  F(u)=sum_j ((u^T x_j)^2-lambda)_+.

The best decision including the option of doing nothing has gain
G(u)=(F(u)-c)_+. Indeed, activate precisely the contexts whose
squared projection exceeds lambda (ties immaterial). All 2^J
subsets need not be enumerated for a fixed u.

Define the global one-rule oracle F*=max_{||u||=1} F(u), and
G*=(F*-c)_+. The maximum exists by compactness and continuity.
For a subset A of contexts let M_A=sum_{j in A} x_j x_j^T.
Equivalently,

    F* = max_A [lambda_max(M_A)-lambda |A|],

including empty A with value zero. This follows by exchanging
the finite subset maximum and the unit-sphere maximum. Although
this representation may involve exponentially many subsets, the
next bound supplies a polynomial candidate search.

## 2. Anchor enumeration theorem

Suppose F*>0, choose an optimal nonempty A*, let M=M_A*,
s=lambda_max(M)>0, and E=tr(M)=sum_{j in A*}||x_j||².
Let u* be a unit top eigenvector. Then

    sum_{j in A*}(u*^T x_j)^2=s.

For every nonzero x_j write v_j=x_j/||x_j||. The weighted average
of (u*^T v_j)^2 with weights ||x_j||²/E equals s/E. Consequently
some nonzero member of A* satisfies (u*^T v_j)^2>=s/E.

Since M is positive semidefinite, M - s u*u*^T is also positive
semidefinite (choose an orthonormal eigenbasis with u* first).
For that member,

    v_j^T M v_j >= s (u*^T v_j)^2 >= s²/E.

Using all members of A* as a candidate bundle, and then allowing the
best subset for v_j, gives

    F(v_j) >= v_j^T M v_j - lambda |A*|
            >= F* - s(1-s/E).

Thus enumerate the J nonzero normalized residual columns, score each
against all J columns, and choose the best. Calling its gain G_anchor,

    G_anchor >= max(0, G* - s(1-s/E)).

Here the positive part is legitimate because G_anchor>=0. If G*=0
the trivial bound is sufficient. Cost O(d J²) arithmetic (or a Gram
matrix and normalization); no search over 2^J bundles. The guarantee
depends on the *spectral purity* p=s/E of the optimal bundle, not on
global purity across all contexts. Distracting orthogonal rules outside
A* do not enter the error term. If A* is rank one, p=1, the anchor
search attains the exact oracle. If p is small, or the setup cost
makes the oracle gain small, the bound may be vacuous.

This result is stronger than asserting that one large individual
effect can pay the setup cost: every individual edit can be harmful
while its anchor direction represents a collectively beneficial bundle.
The source of the guarantee is the coherent low-dimensional structure.
It does not imply polynomial optimisation of arbitrary sparse PCA or
general overlapping multirule models.

## 3. Refinement without losing the constructive guarantee

For any starting unit u, compute A(u)={j:(u^T x_j)^2>lambda}.
If nonempty, replace u by any unit top eigenvector of M_A(u).
Then F(new)>=F(old): the fixed subset objective improves by the
Rayleigh principle, and reoptimising its membership cannot decrease it.
Keep the best-so-far candidate, including the original anchor. This
retains the above oracle bound even if refinement terminates early.
If both membership changes and spectral updates require strict
improvement, the number of different activated subsets is finite
(though exponential in the worst case). No polynomial iteration bound
or global convergence is claimed. One can cap iterations explicitly,
keeping the O(d J²) initial candidate guarantee.

This is conventional alternating sparse rank-one fitting. The proposed
self-abstraction use is to identify an executable bundle of context
uses, charge its one-off definition cost, retain independently supported
old functions, then propose further corrections on joint residuals.
The proof is for one residual step. It does not say that sequential
greedy additions are globally optimal for many overlapping directions.

## 4. Noisy discovery and honest confirmation

Suppose discovery estimates z_j of x_j are available, with
||z_j-x_j||<=e_j on a joint good event. Define
D=sum_j (2||x_j|| e_j+e_j²). For every unit u,

    |(u^T z_j)^2-(u^T x_j)^2| <= 2||x_j|| e_j+e_j².

The map a -> (a-lambda)_+ is 1-Lipschitz, hence
sup_u |F_z(u)-F_x(u)|<=D. The same holds for G after the setup
cost. Apply Section 2 to the observed z vectors, obtaining a
data-dependent anchor with loss at most B_z=s_z(1-s_z/E_z)
relative to the observed one-rule oracle. Then

    G_x(u_hat) >= max(0, G_x* - 2D - B_z).

If F_z*=0, set B_z=0; a trivial observed decision of zero satisfies
the inequality without selecting a direction. This deterministic
perturbation bound is conservative in high dimension; no claim that
normwise recovery is necessary. B_z depends on the uncomputed
observed oracle subset, so this is a theoretical comparison, not
a usable a posteriori certificate in general.

For actual confirmation, take a finite list of K unit templates
fixed by discovery data, and an independent Gaussian measurement
of each scalar projection Z_kj with mean u_k^T x_j and known SD
sigma_j (may depend on sample support). Conditional on discovery,
a simultaneous union bound over KJ projections gives, with
probability >=1-alpha,

    |Z_kj-u_k^T x_j| <= b_j
    b_j=sigma_j sqrt(2 log(2KJ/alpha)).

No independence across templates is needed; contexts may also
be correlated if each conditional marginal bound remains valid.
Thus lower and upper squared-effect bounds are

    l_kj=(|Z_kj|-b_j)_+²,
    h_kj=(|Z_kj|+b_j)².

A *certified* bundle uses contexts with l_kj>lambda and is accepted
only if sum_j (l_kj-lambda)_+ > c. Every accepted template-use
bundle has positive population-optimal gain simultaneously, even
if selected using these confirmation measurements. A group-wide
certificate does NOT establish that individual primitive identities
or mechanism boundaries are correct. Fitting the actual coefficients
requires a fresh split or a separate estimation-risk bound; the
certificate is about optimal coefficients in the proposed direction.
The paired prediction-loss bound in AMORTISED_ABSTRACTION.md can
instead directly certify a fixed fitted endpoint.

For each fixed candidate k, the loss from this conservative
certificate, relative to population-optimal uses of that candidate,
is at most sum_j [(u_k^T x_j)^2-l_kj] (nonnegative on the good event).
If the learner selects the largest certified gain among K candidates,
the same bound for the best population candidate suffices. In
particular, a polynomial discovery bank plus independent scalar
confirmation can turn a potential coordinated edit into a valid
proposal without testing every subset as a separate hypothesis.

## 5. What remains

The cost c is the same for every template here, and must include
its definition cost. If the template is a dense arbitrary vector,
the direction may be expensive; a simple symbolic motif or a
previously encoded rule can have a smaller cost. Direction-dependent
costs need a different oracle guarantee. Arbitrary overlap creates
conditional dependence between residual rules and may invalidate
simple additive gains. Neither the anchor guarantee nor the
alternating update proves a universal advantage over joint
factorisation, sparse PCA or multitask group regularisation.

Next bridge: use learned rather than supplied residual coordinates
and derive a *multi-rule* bound accounting for overlaps, actual
description lengths, jointly fitted coefficients and private
residuals. An independently confirmed rule may be revised after
other rules are learned; no permanent boundary or blacklist is
implied by the one-step certificate.

Probability and spectral proof above are analytical. Lean
certificates separately check the scalar spectral bound, finite
weighted averaging, positive-part perturbation, and edit margins.
