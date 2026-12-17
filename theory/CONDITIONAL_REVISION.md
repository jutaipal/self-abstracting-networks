# Conditional evidence for revisable abstractions

17 December 2026. Analytical explanation of the factorial experiment
in experiments/nonlinear_composition/CONDITIONAL_RESULTS.md.

## Why raw contrasts can be a poor discovery representation

For pair (i,j), independent equal-variance source vertex errors give
contrast noise E_ij = eps_ij - eps_i - eps_j + eps_0.
For two unordered pairs A,B, in any one output coordinate,

    Cov(E_A,E_B) = sigma² (1 + |A intersect B| + 1[A=B]).

Every pair therefore shares the baseline noise; pairs sharing a TF
also share its singleton noise. In particular the pair-noise Gram
matrix is sigma² (11^T + HH^T + I), with H the unsigned pair-node
incidence matrix. Treating different estimated pair effects as
independent would misrepresent their noise structure. Although the
noise expectation in output-coordinate covariance is isotropic,
a single realized shared nuisance error can create apparently
coherent directions across many pair estimates. Reusing an independently
learned main-effect prior and jointly fitting all source vertices
can shrink these nuisance errors, but an incorrect prior may also
introduce systematic error. No claim that the raw contrast is biased.

## Conditional estimate, not a new source of information

For a supplied linear-Gaussian model Y = X theta + eps, independent
prior theta~N(0,V) and noise eps~N(0,Sigma), the posterior mean is

    m(Y) = V X^T (X V X^T + Sigma)^(-1) Y.

This is also the joint ridge solution when V is invertible,
and extends to singular V by restricting to its support. For any
data-dependent proposal estimator a(Y) with finite second moment,
conditioning on Y gives the exact squared-loss decomposition

    E ||theta - a(Y)||² =
    E ||theta - m(Y)||² + E ||m(Y) - a(Y)||².

The cross term vanishes since E[theta-m(Y)|Y]=0. This is an
integrated Bayes-risk identity under the stated prior, not a
uniform guarantee for a fixed unknown truth or a misspecified
prior. The fitted interaction coefficients are a useful proposal
statistic, not independent confirmation evidence or an unbiased
estimate of all weak effects. Any conventional empirical Bayes
or multivariate regression algorithm can exploit the same facts.

## Validate the entire computation

For a predictor fitted using D and a validation measurement
Y_C = f_true + eps_C, with independent zero-mean validation noise,
conditional on D,

    E ||Y_C - f_hat_D||² = ||f_true-f_hat_D||² + tr Cov(eps_C).

Thus comparing complete independently fitted predictions on the
same C vertices estimates their risk differences on those vertices.
It is not automatically a guarantee on a held-out distribution
of higher-order combinations. Selecting the best of many candidates
on C incurs selection uncertainty; use a separate final test,
simultaneous bounds, or suitable nested validation. Refit on all
source data only after model selection; the selected refitted
predictor is not the fixed predictor originally evaluated on C.

The factorial evidence indicates that both the proposal statistic
and the whole-model validation criterion matter. Same-evidence
continuous covariance regularization is a stronger comparator than
raw-contrast PCA; the small fresh follow-up still favors partial
retention under exact old/new subspace structure. See
experiments/nonlinear_composition/SAME_EVIDENCE_RESULTS.md.

These are standard covariance and conditional-expectation identities,
analytical rather than new machine-checked proofs. They explain a
specific design choice, not a new theorem of neural convergence.
