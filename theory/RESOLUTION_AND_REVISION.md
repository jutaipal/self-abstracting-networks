# Statistical resolution and revisable equivalence

18 December 2026. Follow-up to ENDOGENOUS_HIERARCHY.md and the negative
dual-confirmation experiment. Why indiscriminate orthogonalization or
inversion of almost identical mechanisms need not improve learning.

## Exact shared/contrast decomposition

Let u,v be two known unit representations with signed cosine rho in
[0,1) (orient v to make rho nonnegative, changing its coefficient sign
as needed). Observe Y=u a^T+v b^T+Z where a,b are unknown response
vectors and Z has iid standard Gaussian entries. Define

    h+=(u+v)/sqrt(2(1+rho)),
    h-=(u-v)/sqrt(2(1-rho)).

These are orthogonal unit vectors. Projecting gives independent
Gaussian vector observations (conditional on u,v fixed independently
of the noise):

    Y^T h+ = sqrt((1+rho)/2) (a+b) + g+,
    Y^T h- = sqrt((1-rho)/2) (a-b) + g-.

The remaining orthogonal components are pure noise for this model.
This is an exact sufficient-statistic decomposition, not an
approximation. The shared computation remains strongly observed even
as rho->1; the distinguishing computation becomes poorly observed.
If we use the full inverse to estimate a,b separately, the noise
variance in each recovered coordinate is 1/(1-rho^2); the contrast
(a-b) has variance 2/(1-rho). Full inversion pays the latter cost
even if the distinction has no support.

## Information cost of a split

Compare the true mean M=u a^T+v b^T to its merged model
M0=(u+v)(a+b)^T/2 (same shared effect). The difference is
M-M0=(u-v)(a-b)^T/2. With n independent repeated matrices and
entrywise noise variance sigma^2, the Gaussian KL is exactly

    KL(P_M || P_M0) = n (1-rho) ||a-b||^2/(4 sigma^2).

By Pinsker, any level-alpha test of this fixed merged null has power
at most alpha+sqrt(n(1-rho)||a-b||^2/(8 sigma^2)), capped at 1.
Even a truth-specific test cannot reliably distinguish when this
quantity is small. Conversely if the contrast direction in response
space is known from independent evidence, project h- onto that
unit direction: the scalar noncentrality squared is
n(1-rho)<a-b,w>^2/(2 sigma^2), and ordinary Gaussian tests apply.
If the output direction is unknown, an additional search or
high-dimensional detection cost applies.

The statistical granularity of a useful abstraction is therefore
conditional on the evidence and the computation being queried.
An equivalence supported for one context can be rejected when
another context supplies sufficiently informative contrast evidence.
The general (sum) and distinguishing (difference) coordinates are
orthogonal in this model; fitting a supported difference need not
erase the shared computation. Absence of significant contrast
evidence is not proof of equality, and the merge predictor has
bias energy (1-rho)||a-b||^2/2 in Frobenius prediction metric.
One can retain the contrast hypothesis in evidence memory without
executing a high-variance private coefficient estimate.

## Generalization to a known bank

For U with singular value decomposition U=L D R^T, Y=U B+Z,
the independent orthogonal queries L^T Y observe D R^T B with
isotropic Gaussian noise. Inverting each singular direction scales
variance as 1/d_i^2; dropping it loses energy d_i^2 ||(R^T B)_i||^2.
In this whitened matrix model these are exactly the bias-variance
terms. A correct partial representation can retain strongly
supported directions, and a new context may supply evidence for a
weak direction. This is conventional spectral estimation; it does
not prove that a singular basis is the biologically correct
representation, or that the latent bank can be learned at no cost.
Unknown parents produce additional nuisance terms, so a test that
ignores them can be biased. Independent evidence or justified
nuisance models are necessary.

## Implication for the closure theorem

The preceding closure theorem works with exact distinguishable
primitives and small cross-talk. Near-duplicate primitives violate
that regime. The paired experiment shows that direct dualization
does not repair the problem automatically, because unknown
mechanisms still leak and noise is amplified. The present identities
supply a principled replacement target: test and store shared and
distinguishing computations separately, and activate distinctions
only when supported in the relevant context. The next theorem
would recover a statistical closure of partially resolved
equivalence classes, with uncertainty on unresolved rules, rather
than asserting exact recovery of every original label. This extension
is not proved here. No claim of priority for SVD, Gaussian KL,
Pinsker or contrast testing.
