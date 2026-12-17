# Accessible signal lost to global regularisation (AS001)

## Scope and result

A precise separation between statistical detectability and a restricted
learning trajectory. Not a theorem about all CNNs or all regularisers.
This is an orthogonal Gaussian sequence model, equivalently fixed
orthogonal regression after whitening the prediction coordinates.
The standard spectral early-stopping and thresholding identities are
not claimed as new. The contribution is the explicit incompatibility
criterion and its proposed mechanism-resolved test.

Observe z = theta + eps, eps ~ N(0,v I_d), v>0, d=m+1. Exactly one
nonzero coordinate has theta_0=a>0 (index unknown to the detector),
m null directions. Squared prediction risk is Euclidean squared error.
Learning rates of the signal and null coordinates satisfy
0<lambda_s<=lambda_i, i>0. Gradient flow of the diagonal quadratic
(1/2) sum_i lambda_i (w_i-z_i)^2 from w=0 has
w_i(t)=g_i(t) z_i, g_i=1-exp(-lambda_i t).

For a deterministic t,
R(t)=a^2(1-g_s)^2+v g_s^2+v sum_i>0 g_i^2.
Expected signed mechanism recovery is E[w_s]/a=g_s.
For q in (0,1), at all t with g_s>=q, all g_i>=q, so
R(t)>=mvq^2. Since R(0)=a^2, if mvq^2>a^2 every global risk
minimiser has expected recovery <q. This is a sufficient
condition, not necessary. A stronger bound follows immediately:
R(t)>=a^2(1-g_s)^2+(m+1)v g_s^2
>= a^2 (m+1)v/(a^2+(m+1)v) by completing the square.
Equal learning rates attain this lower bound at
g_s=a^2/(a^2+(m+1)v). These bounds also apply to any deterministic
linear spectral shrinkage rule whose null gains dominate the signal
gain, including scalar ridge on the same diagonal quadratic.
They do not cover feature-specific penalties, arbitrary adaptive
preconditioning or general nonlinear trajectories.

## Detectability at the very same sample size

With b=sqrt(2v log(2d/delta)), the Gaussian tail and union bound
give Pr(max_i |eps_i|<=b)>=1-delta. If a>2b, hard thresholding z
at b selects exactly the true coordinate on this event, despite
not knowing the index. Its fitted coefficient error is at most b,
and the achieved signed recovery is at least 1-b/a. More generally
a>b/(1-q) suffices for recovery q on the good event, provided a>2b.
This is a high-probability statement, not an unconditional risk
bound. A known-support refit has expected risk v; a separate
independent refit after successful selection has conditional risk v.
Charge the discovery/confirmation split when comparing methods.
No independent refit required for the stated high-probability bound.

There is a broad nonempty regime as m grows:
8 log(2(m+1)/delta)<a^2/v<m q^2.
For a=10, v=1, m=1000, delta=.05, q=.5,
b=4.6037 approximately; both inequalities hold. Even identical
rates give best deterministic global recovery 100/1101=.09083
and best risk 90.9173; the same data permit successful detection
with probability >=.95 and recovered amplitude >=.5396.
For a fixed q near 1 the detection requirement is stronger;
this is still possible for sufficiently large m. This is
a logarithmic search cost versus a linear estimation cost,
not information creation by abstraction.

## Data-dependent stopping: a pathwise version

Let E be the event max_i |eps_i|<=b. On E, if realised
w_s(t)/a>=q, then g_s>=q a/(a+b). Thus realised error
||w(t)-theta||^2 >= (qa/(a+b))^2 sum_i>0 eps_i^2.
If this is >a^2, even a truth-oracle stopping rule looking at the
entire trajectory cannot attain q while minimising realised squared
error (zero time is available). For independent Gaussian noise,
sum eps_i^2/v ~ chi-square_m; a standard lower tail bound gives
sum eps_i^2 >= v(m-2 sqrt(m log(1/eta))) with probability >=1-eta.
By union bound the two events hold with probability >=1-delta-eta.
This bound may be vacuous for small m. It does not assume stopping
is independent of noise. The same event can guarantee threshold
recovery q when a>2b and a-b>=qa. For m=1000,a=10,v=1,q=.5,
delta=eta=.05, the pathwise lower bound is >100, and the threshold
recovery >=.539, so there is at least .90 joint probability of
separation. Strict inequalities avoid ties. This stronger statement
compares truth-oracle risk per draw, not validation-selected networks.

## Link to rarity and recursive abstraction

In orthogonal fixed-design regression with centered binary feature
variance p(1-p), beta conditional effect, noise sigma^2, n observations,
a^2=beta^2 p(1-p), v=sigma^2/n in normalised prediction coordinates.
This translation requires exact orthogonality / common variance and
does not hold automatically for overlapping motifs. The window
8 log(2d/delta) < n beta^2 p(1-p)/sigma^2 < m q^2
makes the separation explicit. Rarity reduces prediction energy even
if conditional effect is large. A correct sparse or shared representation
can reduce nuisance dimension; incorrect restrictions cause bias.
This is an existence/separation result for global spectral shrinkage,
not a theorem that nonlinear CNNs exhibit this rate ordering, or
that self-abstraction beats thresholding, sparse regression or joint
Bayesian estimation. A recursive extension would need valid discovery
of feature identities and shared rules, accounting for adaptation
and multiple testing. For related rare effects, aggregate evidence in
a correct group; for counterexamples retain complementary queries.

## Empirical diagnostic

See the mechanism branch noise_dynamics protocol. Directly measure
fitting of independently resampled label noise rather than infer it
from an increasing validation loss. Estimate conditional bias and
variance of predictions and motif interventions from two independent
label-noise replicates on exactly the same sequences, with fixed
initialisation and minibatch order. The target is the ordering of
these quantities as learning proceeds, and whether an evidence-based
feature learner changes it. Existing MR001 traces alone cannot
identify the cause of overfitting.

## Related literature

Ali, Kolter, Tibshirani, A Continuous-Time View of Early Stopping for
Least Squares Regression (AISTATS 2019),
https://proceedings.mlr.press/v89/ali19a.html.
Donoho, De-noising by soft-thresholding (IEEE TIT 1995),
https://doi.org/10.1109/18.382009.
Pezeshki et al., Gradient Starvation: A Learning Proclivity in Neural
Networks (NeurIPS 2021), https://arxiv.org/abs/2011.09468
(classification/cross-entropy, not this squared-loss example).
The separation is derived from established tools; no priority claim.
Lean file checks algebraic implications only; probability and ODE
derivations are analytical. 
