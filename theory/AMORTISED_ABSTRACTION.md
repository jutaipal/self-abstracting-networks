# Amortised abstraction and certified coordinated reconstruction

17 December 2026. Follow-up to
COLLECTIVE_COUNTEREXAMPLES.md, LEARNED_COUNTEREXAMPLE_FAMILIES.md and
ANCHOR_PATHS.md. Aim: connect shared statistical discovery to a
complexity-penalised optimisation barrier and valid endpoint selection.
The mathematical results are conditional on a supplied finite candidate
language, not a universal theorem about neural learning.

## 1. A reusable rule can pay for itself only collectively

Consider J regression contexts. In each context the existing parent
predictor has been subtracted, and a candidate correction direction u
has unit norm in a common m-dimensional whitened population feature
space. The truth in context j is theta_j (a vector); context weight w_j
is positive. A parent-only model has excess risk R0=sum_j w_j||theta_j||².
Population squared loss is additive across contexts. If we add u with a
freely fitted scalar coefficient in context j, the optimal coefficient
is <u,theta_j> and the reduction in weighted risk is

    g_j = w_j <u,theta_j>².

Charge a one-off complexity L>0 for defining the reusable rule and
one unit for each context-specific coefficient that uses it. For an
active set A of contexts and penalty lambda>0,

    J(A) - J(empty) = lambda L - sum_(j in A)(g_j-lambda),
                                                     A nonempty.
    J(empty)-J(empty) = 0.

This cost is an explicit model of structural description, not an
automatic MDL theorem. In particular L must include the actual cost of
the template unless the template was already encoded in a shared
dictionary. Computational work and data storage are separate costs.

**Amortised abstraction theorem.** Let h_j=g_j-lambda, and
H=sum_j max(h_j,0). The global optimum within this single-rule family
is either the parent alone (if H<=lambda L), or the rule used in all
contexts with positive h_j (if H>lambda L); contexts with h_j=0 can
be included or omitted. Its objective improvement is exactly

    max(0,H-lambda L).

Proof: every active set has sum h_j <= H, and the set of positive
h_j achieves H. When H>lambda L that set is nonempty; otherwise
no nonempty set strictly improves the parent.

**Strict local barrier.** If every h_j<=h_max with h_max>0, and
q*h_max<lambda L<H, then every nonempty edit activating this rule
in at most q contexts strictly worsens the penalised objective.
Nevertheless a coordinated edit activating all positive contexts
strictly improves it. This holds for exact population risks, with
optimal coefficient fitting, no measurement noise and no numerical
failure. It is a barrier in the charged representation space,
not a statement about unpenalised continuous training.

Example: J=8, g_j=1.5, lambda=1, L=3. Each individual coefficient
has net gain .5 before the shared setup cost. Every edit of up to
five contexts increases the objective; all eight decrease it by 1.
If a local method allows activation of the shared primitive at
zero use, that step costs lambda L, so strict descent also rejects it.
If the rule is already stored and its definition cost is genuinely
sunk, L=0 and this particular barrier disappears. This is exactly
why reusable evidence and the executable graph should be distinguished.

The barrier is not a proof of intractability: a method that evaluates
the entire bundle solves this example immediately. A full joint
optimizer or group regularizer can exploit the same structure.

## 2. Private corrections and representation cost

For illustration, let the m orthogonal coordinates of theta_j all
have the same magnitude d_j, and let u be their common normalized
sign vector. Use w_j=1 here. A private coordinate with one coefficient
costs lambda and improves risk by d_j². If d_j²<lambda then any
nonempty set of private coordinates increases the objective relative
to the parent, since gains add. However the shared direction has
g_j=m*d_j². The shared rule can be worthwhile if

    sum_j max(m*d_j²-lambda,0)>lambda L.

If the sign vector is arbitrary and must be explicitly encoded,
L may scale with m. The gain is amortised only across sufficient
contexts. If u is a short sequence rule, L can instead be small.
No assumption that every generalisation is automatically simple.

When u is a learned imperfect template, replace g_j with
m*d_j²*a_j, where a_j is its squared alignment with the true
unit direction in context j. The same decision criterion holds;
if alignment is low or a context does not share the rule, its
h_j can be negative. The optimum then excludes it. A false rule
does not become beneficial just by having many members if it has
no predictive gain. Additional nonorthogonal private features
require joint fitting and cannot be priced by simply summing
marginal gains.

If the coefficient is estimated from independent fitting observations
with variance v_j, its expected weighted excess risk relative to
the population-optimal coefficient increases by w_j*v_j.
In that comparison the expected gain is g_j-w_j*v_j. This is an
exact identity for an unbiased scalar estimate; it is not a bound
for arbitrary adaptive nonlinear fitting. Existing parent errors
also have to be accounted for in a real problem.

## 3. A reversible path: expansion, redistribution, contraction

The previous theorem concerns endpoints. To see why temporary
expansion is a valid computational operation, take two regression
graphs G0 and G1 with predictions f0 and f1 and finite complexity.
Allow an expanded graph with both subnetworks and a scalar gate t.
It represents f_t=(1-t)f0+t f1, 0<=t<=1. For squared population loss,

    R(f_t)=(1-t)R(f0)+t R(f1)-t(1-t)E[(f1-f0)^2].

Thus if R(f1)<=R(f0), every point of the path has risk <=R(f0),
even though the complexity of the temporary graph may exceed both
endpoint complexities. If R(f1)>R(f0) but J(G1)<J(G0) owing to
compression, the same identity bounds the path risk by
max(R(f0),R(f1)); it does not guarantee a risk-nonincreasing path
from f0. At t=0 the old function is exactly preserved; at t=1 the
old branch can be removed. This is the function-level analogue
of the restricted factorized anchor path already proved in
ANCHOR_PATHS.md. The path assumes both endpoint graphs are known
and can be stored temporarily; it does not discover G1. There is
no claim that J decreases inside the expansion.

## 4. Independently certified edits with a description budget

Take a separate fixed confirmation design of n observations and
Y=mu+epsilon with epsilon~N(0,sigma² I). A finite or countable
library of predictors f_g is constructed from independent
discovery data; condition on that data and on the confirmation
covariates. Predictors, code lengths ell_g>=0, complexity C_g and
lambda are now fixed. Assume Kraft weights sum_g exp(-ell_g)<=1
(lengths in nats). This can be a conditional code for predictors
given discovery memory, not a claim that memory is free.

Define R_g=||mu-f_g||²/n, empirical loss L_g=||Y-f_g||²/n, and
J_g=R_g+lambda C_g. For any two candidates g,h, subtract losses:

    (L_g-L_h)-(R_g-R_h) = 2 epsilon^T(f_h-f_g)/n.

It is exactly zero-mean Gaussian with standard deviation
2 sigma||f_h-f_g||/n, including degenerate equal predictors.

Allocate a two-sided failure probability
alpha exp(-ell_g-ell_h) to each ordered pair. Gaussian tails
and the union bound give, with probability at least 1-alpha,
simultaneously for every pair,

    |(L_g-L_h)-(R_g-R_h)| <= B(g,h),

    B(g,h)= (2 sigma||f_h-f_g||/n)
            sqrt(2[ell_g+ell_h+log(2/alpha)]).

Countable union is valid; no independence of pair statistics is
needed. Thus accept a compound reconstruction g->h only when

    L_g-L_h + lambda(C_g-C_h) > B(g,h)+eta,

where eta>=0 is a chosen minimum improvement. On the simultaneous
event every accepted endpoint strictly lowers population J by
more than eta. The library may be searched adaptively on the
same confirmation responses because the bound covers all pairs
in advance. It is NOT valid to fit new unrestricted predictors
or assign retrospective cheap code lengths using those same
responses. For new data-dependent libraries use separate
confirmation, predictable summable error budgets, or another
valid adaptive inference mechanism.

For eta>0, the number of accepted edits is at most
J(initial)/eta when J is nonnegative. For eta=0 and a finite
library, strict descent forbids revisiting any representation
and bounds the count by library size minus one. With infinite
libraries and eta=0, termination is not implied.

**Terminal oracle bound.** Suppose the procedure stops at g and
has actually checked every h in a proposal neighbourhood N(g).
If no h passes the above certificate, then on the same event

    J_g <= J_h + 2 B(g,h)+eta, for all h in N(g).

Proof: no acceptance gives empirical objective difference
<= B+eta; the simultaneous event adds at most another B.
Thus exhaustive access to the library yields an approximate
global oracle inequality; a restricted neighbourhood yields
only a local inequality. A single bundled candidate close to
the best representation can be enough. The theorem gives no
guarantee that an inexpensive proposal mechanism finds it.
If N(g) excludes the coordinated edit from Section 1, its
terminal bound says nothing about that better model.

Note: R is fixed-design conditional risk here, not automatically
population generalisation to new covariates. For a population
oracle inequality one needs a separate design-sampling bound or
a randomized evaluation protocol. Model parameters fitted on
confirmation after selection also require another risk argument.

## 5. Combining the strands

- Discovery/transfer: previous evidence can identify a direction
  whose collective contrast has larger statistical power than
  separate tests of its constituents.
- Complexity: that direction can be useful only after its one-off
  cost is amortised over enough computations, creating a genuine
  finite-move objective barrier.
- Reconstruction: an expanded representation can preserve old
  predictions while moving toward a better endpoint; temporary
  complexity need not be monotone.
- Evidence: simultaneous pairwise confidence margins can certify
  compound changes without rewarding repeated searches of noise.
  Endpoint descent plus a global proposal oracle would imply a
  near-optimal terminal state; local proposals alone cannot.

This is a restricted mathematical bridge, not a new universal
convergence theorem. Setup costs, block activation, Gaussian
paired loss tests and union-bound model selection are established
mathematical ideas. The contribution here is to put the mechanisms
in one explicit model and isolate the missing assumption:
a statistically and computationally attainable proposal of a
useful coordinated edit. Next: learn overlapping latent rule
templates in a matrix benchmark, pay their true description costs,
compare a joint group/factor model, and test the effect of
evaluating bundles versus single-context changes.
