# Recursive accessibility at fixed ambient dimension

17 December 2026. Extends ACCESSIBLE_SIGNAL.md and RECURSIVE_DISCOVERY.md.
A constructive Gaussian sequence/matrix separation: exact learned sparse
abstractions recursively expose new sparse mechanisms, while global
shrinkage suppresses them even AFTER the correct parent is supplied.
The ambient dimension does not change. This is a restricted existence
theorem, not a claim about arbitrary CNNs or unknown graph topologies.

## 1. Model and finite-sample recovery

For d>=2, fixed depth L, unknown independent signed sparse unit vectors
u_j in R^d (j=0,...,L). Their supports of prescribed sizes s_j are
uniform subsets, and their nonzero entries are independent signs
divided by sqrt(s_j). Sizes need not be supplied to the algorithm.
Observe anchor W=sqrt(S_0)u_0+g and independent edge matrices
Y_j=sqrt(S_j)u_(j-1)u_j^T+Z_j, with iid standard Gaussian noise.
All noises independent conditional on the hidden vectors.
Chain order is supplied; no true supports, signs, or parent vectors
are supplied. S_j denotes total squared signal energy, not amplitude.

Put b=sqrt(2 log(2d(L+1)/delta)), choose 0<delta<1, and use
T=2b. Assume S_j>=16 s_j b^2 for every j. Given a vector query q,
retain coordinates |q_i|>T and replace them by their signs divided
by the square root of their number. Empty selection stops the chain.
Start with q=W; thereafter q=Y_j^T uhat_(j-1).

For an exact parent estimate, q=sqrt(S_j)u_j+N(0,I_d); independence
of the current matrix gives this conditional on all previous evidence
and latent directions. Every active coordinate has absolute mean
>=4b, every null has mean zero. On max |noise_i|<=b, all active
coordinates exceed 2b with correct sign and all nulls lie below it.
Hence uhat_j=u_j exactly. The conditional failure probability is at
most 2d exp(-b^2/2)=delta/(L+1), by Gaussian tails and a union bound.
Induction and the first-failure union bound give

    Pr(all L+1 signed supports and directions recovered) >=1-delta.

No independent confirmation matrix is needed for this prespecified
threshold procedure under the model. For a true absent edge
(standard Gaussian matrix), conditional on any unit estimate from
earlier independent data, the query is standard Gaussian, so the
probability of accepting that edge is <=delta/(L+1); stop on empty.
This does not automatically calibrate other hypotheses selected
from the same current data. Exact sign recovery relies on the
equal-magnitude signed support model; arbitrary real weights do
not enjoy exact recovery.

## 2. Isolated edge-local tests cannot detect the same mechanisms

For independent sparse signed u,v of support sizes s,t, consider the
mixture Q of Y=sqrt(S)uv^T+Z and null P=Z. For two independent
prior draws, A=<u,u'> and B=<v,v'> are independent.
Conditional on the two supports, A is a sum of k<=s independent
Rademacher variables divided by s. Hence
E exp(x A)<=exp(x^2/(2s)); analogously for B with t.
The Gaussian likelihood ratio gives

    1+chi^2(Q||P)=E exp(S A B)
                 <= E exp(S^2 A^2/(2t))
                 <= (1-S^2/(st))^(-1/2),  S^2<st.

The final step uses the Gaussian integral representation of exp(c A^2)
and the subGaussian bound for A. Consequently any level-alpha test
using only this edge has average power at most
alpha + (1/2)sqrt((1-S^2/(st))^(-1/2)-1).
This is a mixture-average, hence worst-direction impossibility, not
a pointwise power bound. Multiple independent matrices for this
edge require replacing S by their summed energy.

## 3. Global shrinkage fails even after successful abstraction

Grant the correct parent for free; q=theta+g with
theta=sqrt(S)u_j, support size s, g standard Gaussian.
Common scalar gain h in [0,1] gives expected risk

    R(h)=S(1-h)^2+d h^2,
    h_opt=S/(S+d),   R_opt=S*d/(S+d).

Here signed average mechanism recovery E<theta,hq>/S=h.
For deterministic unequal gains h_i>=0 let hbar be the average
over the true support. If every null gain is >=hbar, then null
variance alone is >=(d-s)hbar^2. Thus any hbar>=q0 with
(d-s)q0^2>S is worse than the zero predictor. No universal
assumption that neural spectra satisfy this ordering.

An even stronger result for the common-gain path: allow hindsight
selection using the TRUE theta and realised noise. For any nonzero
query the squared-risk minimiser over [0,1] is
h*=clip(<theta,q>/||q||^2,0,1).
If S->infinity and S/d->0, <theta,q>/S->1 in probability
(variance 1/S), and ||q||^2/d->1 in probability
(chi-square concentration and cross term). Hence h*=(1+o_P(1))S/d,
and realised signed recovery <theta,h*q>/S also equals
(1+o_P(1))S/d->0. Any deterministic schedule whose range is
[0,1) has the same infimum (the interior minimiser is attained
with probability tending to one). This is not a bound on
coordinate-specific shrinkage, nonlinear adaptive fitting, or
sparse regression.

Selective thresholding in Section 1 recovers ALL support and signs.
For unknown S, estimate the coefficient on the recovered unit
direction from an independent repeat q' (or edge matrix projected
onto the learned parent and child). Conditional on exact recovery
its amplitude estimate has variance 1, instead of d nuisance
coefficients; relative MSE 1/S. Charge the additional data if
using such a refit, and also give it to the comparator.

## 4. Fixed-ambient recursive separation theorem

Fix arbitrary finite L>=1. Let d->infinity and choose
s_j=floor(d^((L+1-j)/(L+1))), delta=1/d, and
S_j=16 s_j b^2 with b as in Section 1.
All vectors and all matrices have the same ambient dimension d.
For j>=1:

    S_j^2/(s_(j-1) s_j)
        =256 b^4 s_j/s_(j-1) -> 0;
    S_j/d -> 0; S_j -> infinity.

The first limit follows from the polynomial support ratio
d^(-1/(L+1)) dominating log^2 d. The second follows from
s_j<=d^(L/(L+1)). The anchor is strong and may be dense.

Therefore:
(i) recursive threshold queries recover every exact signed direction
with probability >=1-1/d;
(ii) at any edge-local size alpha_d->0, no isolated test has
nonvanishing average power, even with unlimited computation;
with fixed L the expected number of isolated discoveries ->0
and probability of any such discovery ->0;
(iii) even after being given the true parent, optimal common
shrinkage recovers a vanishing fraction of each new mechanism
in expectation and under truth-oracle hindsight, whereas
selective discovery recovers its exact normalised representation.

With an independent scalar amplitude refit, the learned rank-one
edge predictor has squared Frobenius error of expected 1
conditional on exact supports, versus omitted-edge energy S_j;
relative error ->0. All statements concern the same distribution
of observations, except the explicitly optional second amplitude
measurement. No information is created by the learned abstraction.
It is a learned query that makes the relevant information usable.

## 5. Wrong abstractions and private directions

If the learned parent has signed cosine rho with the actual parent,
the query mean is rho sqrt(S_j)u_j. The exact support/sign-up-to-global-
sign guarantee requires |rho| sqrt(S_j/s_j)>3b. Thus partial alignment
can suffice; a zero overlap makes the projected experiment exactly
null even if the true edge exists. Never infer absence of a mechanism
from a negative result on a restricted representation.

At the chosen S_j=16 s_j b^2, an independent private parent of
support size s_(j-1) has overlap with any fixed unit learned query
subGaussian with variance proxy <=1/s_(j-1): condition on its
support and apply cosh inequality to the signs. Probability of
|rho|>1/4 <=2 exp(-s_(j-1)/32). On |rho|<=1/4 and the noise
good event, no coordinate exceeds 2b; private sharing is rejected
with probability tending to one. This means "unresolved in this
representation", not "no private mechanism". Keeping independent
evidence or searching alternative abstractions is necessary.
With an imperfect parent the future gain depends on retained
alignment, not just on dimension.

## 6. Interpretation and limits

This links the earlier isolated detection theorem to the global
regularisation theorem in one hierarchy. The exact threshold step
is nonlinear and selective: the statistical search scale is
log d per active coordinate, while the cost of fitting null
directions is proportional to ambient d. The learned direction
reduces the next edge query from d^2 coordinates to d; sparse
selection reduces the retained direction to s coordinates.
The hierarchy gets structurally simpler without changing d.
There is no comparison with a fully joint sparse matrix/tensor
learner given all observations; it can use the same information.
The chain and prior family are supplied, the anchor is strong,
sparsity decreases, the model is rank-one, and the proof is
fixed-depth, not arbitrary growing depth. Exact biological
equivalence and adaptive graph discovery remain open.

Related standard tools: Gaussian sequence support recovery,
matched filtering, sparse spiked matrix detection and likelihood
ratio second moments (e.g. Banks et al., Information-theoretic
bounds and phase transitions in clustering, sparse PCA, and
submatrix localization, https://arxiv.org/abs/1607.05222).
No novelty/priority claim for individual statistical techniques.
Lean certificates cover finite deterministic inequalities, not
the Gaussian integrals, concentration or asymptotic theorem.
