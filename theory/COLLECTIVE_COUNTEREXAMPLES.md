# Collective counterexamples: a detection boundary for revisable abstraction

17 December 2026. Analytical result, complementary to RECURSIVE_DISCOVERY.md,
COLLECTIVE_ABSTRACTION.md and RECURSIVE_ICK.md. Motivation: MR004 individually
confirmed boundary corrections had little power. Can weak, coordinated
counterexamples jointly challenge a previously learned rule? We prove a
finite-sample bound and an asymptotic detection boundary, including the case
where earlier evidence is noisy. This is a Gaussian model, not a theorem
about arbitrary neural learning or novelty over Bayesian multitask inference.

## 1. Model: preserve the parent while discovering a split

There are m supplied pairs of variants of an existing shared feature. In
each pair, both variants have the same baseline mean b_i (a common parent
is the special case b_i=b). The new context has independent observations

    X_i+ = b_i + tau*d/sqrt(2)*S_i + tau*G_i+
    X_i- = b_i - tau*d/sqrt(2)*S_i + tau*G_i-

where S_i are independent uniform signs, G_i+ and G_i- independent
standard normals, tau>0, and d>=0 is the standardized effect size.
All noises independent of signs. The unknown signs define which variant
has the higher effect in this context. The signed contrast

    Y_i = (X_i+ - X_i-)/(sqrt(2)*tau) = d*S_i + G_i

has independent standard Gaussian noise. The pair average retains the
parent b_i exactly in expectation and is independent of the contrast
and signs. Its law is identical under d=0 and d>0, so the original
averages are completely uninformative about the split. One need not
delete the original computation to represent the correction.

Prior independent measurements in another context provide

    W_i = rho*S_i + H_i,   rho>=0,

with independent standard normal H_i. These are evidence about the
direction of a possible revision, not knowledge of the new effect d.
Under H0 (d=0) and H1 (d>0), W has the SAME distribution; under H0
earlier structure need not transfer to the new context. Pairing, the
candidate language and the noise law are supplied; S_i are NOT supplied.
rho is known in the main theorem. We condition on W for valid testing.
No assumption that any individual counterexample is identifiable.

## 2. Exact likelihood-ratio second moment: a joint lower bound

Let P be the joint null law of (W,Y) and Q the joint alternative mixture
over S. Bayes' rule gives the posterior means

    t_i = E[S_i|W_i] = tanh(rho*W_i).

Conditional on W the S_i remain independent. Let kappa=E[t_i^2], in [0,1].
For one coordinate, conditional likelihood ratio against N(0,1) is

    L_i(y|w) = exp(-d^2/2)*(cosh(d*y)+t_i*sinh(d*y)).

For independent posterior draws S_i and S_i', the Gaussian MGF gives

    E_P[L_i^2 | W_i] = E[exp(d^2*S_i*S_i') | W_i]
                     = cosh(d^2) + t_i^2*sinh(d^2).

Independence across coordinates and the common marginal law of W imply
the exact identity

    1 + chi^2(Q||P) = [cosh(d^2)+kappa*sinh(d^2)]^m.

Use log cosh x <= x^2/2 (integrate tanh x <= x for x>=0),
tanh x <= x, and log(1+x)<=x:

    log(1+chi^2) <= m*(d^4/2 + kappa*d^2).

By Cauchy-Schwarz, TV(P,Q) <= (1/2)*sqrt(chi^2(Q||P)).
Thus EVERY level-alpha test, including unlimited-compute joint
procedures using W and Y, has mixture-average power at most

    alpha + (1/2)*sqrt(exp(m*(d^4/2+kappa*d^2))-1),

capped at 1. This also bounds worst-case power over sign configurations
if size is controlled under the specified mixture null (or uniformly
over configurations). It is not a pointwise upper bound for each sign
pattern. The original pair averages add no information in this model.
If m*d^4 and m*kappa*d^2 both tend to zero, no test can separate the
hypotheses with nonvanishing advantage. This is a joint information
bound for this observation law, NOT a restricted-optimiser argument.

In particular without earlier evidence (rho=0, kappa=0), the entire
unknown signed correction is asymptotically undetectable when
d=o(m^(-1/4)), not merely individually undetectable.

## 3. A learned contrast attains the transfer regime

For Q_W=sum_i t_i^2>0 define the new feature statistic

    T = sum_i t_i*Y_i / sqrt(Q_W).

If Q_W=0 do not test this direction. Under H0 conditional on W, T is
exactly N(0,1); thus a one-sided threshold z_(1-alpha), or a two-sided
threshold if the sign of d is unknown, is valid. The weights need not
be accurate for null calibration as long as they are fixed using data
independent of new noise under the null. If K proposed contrast
templates are fixed using earlier/discovery data, Bonferroni alpha/K
or Holm controls FWER even for overlapping templates. Adaptively
choosing templates from Y and then treating them as fixed is invalid.

Under H1, conditional on W,S, T is N(d*A/sqrt(Q_W),1), with
A=sum_i t_i*S_i. Conditional on W, E[A]=Q_W, and independent bounded
summands have ranges of lengths 2*|t_i|. Hoeffding yields

    Pr(A < Q_W - sqrt(2 Q_W log(1/eta)) | W) <= eta.

Consequently, for fixed W satisfying

    d*(sqrt(Q_W)-sqrt(2 log(1/eta))) >=
        z_(1-alpha)+z_(1-beta),

conditional power is at least 1-eta-beta. For K tests replace alpha
with alpha/K. Here eta,beta in (0,1) are failure bounds, not learned
parameters. The bound is conservative at small Q_W. It proves a
finite-sample sufficient condition for collective revision.

Because 0<=t_i^2<=1, Var(Q_W)<=m*kappa, and for kappa>0,
Pr(Q_W<m*kappa/2)<=4/(m*kappa) by Chebyshev. In the weak-effect regime
d -> 0, if m*kappa*d^2 -> infinity, then m*kappa -> infinity, Q_W is
concentrated and the test at any fixed alpha in (0,1) has power ->1.
For vanishing alpha or a growing catalogue require the threshold
to be small relative to d*sqrt(m*kappa); the finite-sample inequality
above states the sufficient condition explicitly.

There is also an unguided test: U=sum_i Y_i^2. Its null mean and
variance are m and 2m; under H1 they are m*(1+d^2) and
2m+4m*d^2 for every fixed sign vector. For d->0, if m*d^4->infinity,
a null-quantile test of U has power ->1 by Chebyshev (a fixed-alpha
null threshold is m+O(sqrt(m))). Combining T and U at alpha/2 each
attains either detectable regime. Together with Section 2 this gives
the order-of-magnitude boundary for weak effects:

    m*d^4 + m*kappa*d^2.

If this vanishes, detection is impossible in the mixture sense; if
it diverges, a combined test is consistent at fixed size (if the
larger term alternates with m, the relevant test can alternate too).
The constant-order transition region is not characterized. The
test uses the supplied Gaussian model, not knowledge of d.

## 4. A nonempty regime of individually invisible counterexamples

For rho>0 fixed, kappa>0 is constant. Set d=m^(-3/8). Then

    m*d^4 = m^(-1/2) -> 0
    m*kappa*d^2 = kappa*m^(1/4) -> infinity.

Every individual observation has vanishing standardized signal;
even the full unguided vector cannot be detected reliably at
controlled size. Yet the independently learned collective contrast
detects the correction with probability tending to one. The original
pair averages have identical distributions under both hypotheses.

Earlier evidence can itself weaken with m. As rho->0,
kappa/rho^2->1: write W=rho*S+H and use
tanh(rho*W)/rho -> H almost surely, with absolute value bounded
by |H|+1 for 0<rho<=1, then dominated convergence. For rho=m^(-a),
d=m^(-b), a,b>0, transfer alone suffices when 2a+2b<1,
whereas unguided detection fails when 4b>1. In particular the
window 1/4<b<1/2-a exists for a<1/4. This is an explicit
statistical-power gain even when each previous measurement is weak.

## 5. Prediction and selective particularisation

Detection is not full boundary recovery. Let a new independent
fitting vector Y' have the same mean d*S and noise variance one.
Retain the parent averages and fit a correction in the learned
direction t:

    d_hat_t = (t^T Y')/(t^T t),
    theta_hat = t*d_hat_t.

Conditional on W,S, with Q_W>0, the exact squared prediction risk is

    E[||theta_hat-d*S||^2 | W,S]
       = m*d^2 - d^2*(t^T S)^2/Q_W + 1.

Proof: orthogonally decompose d*S into its projection on t and
the residual perpendicular to t; fitted noise along the unit t
has variance one, and the cross term is zero. The unedited parent
has contrast risk m*d^2. The learned correction improves it iff
d^2*(t^T S)^2/Q_W > 1. If the independent confirmation accepted
the candidate, the same conditional fit-risk calculation applies
on the acceptance event because Y' is fresh. This is a conditional
risk comparison, not a guarantee that every accepted edit improves
risk. The known sign vector oracle would leave risk 1; unrestricted
per-coordinate estimation has risk m.

For fixed rho>0, Q_W/m -> kappa and (t^T S)/m -> kappa in
probability by the law of large numbers, since E[t*S]=E[t^2].
Therefore the learned direction captures a fraction kappa of the
correction energy asymptotically. More generally if m*kappa->infinity,
the same relative concentration holds by Var(t*S)<=kappa and
Var(t^2)<=kappa. If kappa tends to zero, detection may be consistent
but only a vanishing FRACTION of the direction energy is captured.
Do not claim full recovery based on significant projection. Keep
the original and learned computational directions and unresolved
orthogonal residual evidence; investigate those residuals with
fresh data or valid conditional inference. A nonsignificant residual
is not proof of equivalence. Arbitrary private corrections are not
identified by this theorem.

The same contrast can be reused for future contexts with unknown
scalar effects, including zero or reversed sign, with independent
confirmation. In the supplied model multiple independent previous
contexts W_(i,l)=rho_l*S_i+H_(i,l) with known signed loadings
yield posterior mean tanh(sum_l rho_l W_(i,l)). The sum of rho_l W
has conditional mean S_i*R^2 and variance R^2, where
R^2=sum_l rho_l^2. Thus the effective previous-evidence strength
is R, and all the preceding results apply with rho replaced by R.
This is ordinary Bayesian accumulation; if sharing is incorrect
or loadings unknown, no guarantee follows. A new context must not
be included in the template before its test unless independent
splits or appropriate selective inference are used.

## 6. What is proved and what remains

This establishes a concrete, reversible-edit learning principle:
a shared contrast, learned from noisy external evidence, can reveal
a coordinated correction that is undetectable even in the entire
unguided new-context vector. It also identifies when insufficient
transfer evidence makes discovery impossible even for a joint
learner. The resulting representation has an explicit bias-variance
trade-off and leaves room for supported private effects. The
information comes from earlier observations, not abstraction alone.

The pairing, sign-sharing model, independent Gaussian noises and
known prior/loading are restrictions. A real motif family need not
have paired variants, rank-one corrections or known loading signs.
Joint Bayesian or multitask estimators can exploit exactly the same
structure. We have not proved a general gap against holistic neural
learning, data-dependent discovery of the correct pairing or a
runtime advantage. Next test learned overlapping groups and
inconsistent sharing, including unobserved matrix entries and null
or private interactions, under matched budgets and fresh validation.

The analytic probability derivation is not machine-checked. Any Lean
algebraic certificates and numerical tests are separate.
