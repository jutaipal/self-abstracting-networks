# Strand A — statistical identifiability and discovery power

## Question

What genuine feature identities or predictive functions can be distinguished from noise using the available observations, at specified error and power? Strict identifiability is uniqueness of the population observation law (possibly modulo symmetries); finite-sample detectability, estimation and power are separate questions within this strand. A statistically identifiable feature can still be undetectable at the available sample size, or computationally inaccessible to a particular learner.

Features-first and regularised holistic learning given the same data, model class and structural prior face the same information-theoretic limits. No algorithm creates information by rearranging a representation. A regularised holistic method can use the same prior/catalogue, conditional evidence, sample splitting and sharing. Do not infer a statistical advantage merely from two-stage fitting on the same data.

## A1. Catalogue multiplicity theorem (analytical)

Let D be discovery data, V independent confirmation data (or conditionally valid data). Let C(D) be a random catalogue selected using D, of size K<=M, K>=1, from M possible feature identities. Conditional on D, for each true null in C(D) suppose its confirmation score Z has the two-sided tail bound P(|Z|>=t | D)<=2 exp(-t^2/2), for t>=0. This holds for standard Gaussian nulls; conditional validity must be checked if nuisance parameters or features are fitted. No mutual independence of scores is required.

For familywise error delta in (0,1), set T_K=sqrt(2 ln(2K/delta)). Conditional union bound over true nulls gives

P(any false acceptance | D) <= K*2 exp(-T_K^2/2)=delta.

Taking expectations gives unconditional FWER <=delta, even for random K. The analogous full-family threshold is T_M=sqrt(2 ln(2M/delta)). These are sufficient conservative thresholds, not necessarily optimal; correlated hypotheses may admit less conservative calibration. Leading order at fixed delta with M,K tending to infinity is sqrt(2 ln M) and sqrt(2 ln K). Independent Gaussian maxima also have this leading order; no universal lower bound for arbitrary correlated candidate families is asserted.

The discovery cost, missed genuine features, reduced confirmation sample size and all previous confirmation attempts must count in an end-to-end comparison. Selecting on V and then naively testing as if only K hypotheses had been searched is invalid. For example, selecting the largest absolute null score among M and calling it a one-entry catalogue does not make its null law N(0,1). Valid selective inference or other adaptive-valid methods can replace independent confirmation.

## A2. Power-law detection frontier

Assume retained feature rank j has standardized positive mean mu_j=A j^(-alpha), A>0, alpha>0, unchanged between confirmation procedures. The continuous nominal frontier at mean equal to threshold is k(N)=(A/T_N)^(1/alpha). Thus

k(K)/k(M) = [ln(2M/delta)/ln(2K/delta)]^(1/(2alpha))
          ~ [ln M/ln K]^(1/(2alpha)).

This is a frontier, not the actual number recovered. For fixed per-feature power pi>1/2, Gaussian N(mu_j,1) scores satisfy P(|Z|>=T_N)>=pi if mu_j>=T_N+Phi^(-1)(pi); the resulting sufficient continuous frontier replaces T_N by T_N+Phi^(-1)(pi). Integer ranks, catalogue coverage, true feature count and uncertainty in A matter. Expected true recoveries sum actual powers over retained true features. Recovering *all* target features requires a simultaneous miss bound. If A differs, the nominal ratio acquires (A_K/A_M)^(1/alpha); e.g. for fixed effect and noise, a smaller confirmation sample n_K gives A_K/A_M=sqrt(n_K/n_M). If the power law instead describes squared standardized signal strength/noncentrality (or population variance contribution under comparable standard errors and sample sizes), the ratio exponent is 1/alpha, not 1/(2alpha). Do not conflate gate prevalence, effect amplitude and global importance in simulations.

A lower threshold only helps features retained by the catalogue. The open self-abstraction problem is to construct a compact, reusable catalogue that preserves genuine mechanisms and generates further statistically accessible candidates, not merely to discard hypotheses.

## A3. Correct abstraction reduces estimation variance and can enable discovery

For a Gaussian sequence observation z=theta+epsilon in R^d with isotropic noise covariance tau^2 I, let P=UU^T be a fixed rank-k orthogonal projector, or independently estimated and conditioned on. The projected estimator has risk

E||P z-theta||^2 = ||(I-P)theta||^2 + k tau^2,

versus d tau^2 for unrestricted z. It helps exactly when lost signal energy is less than (d-k)tau^2. In a shared matrix model a known rank-r left basis reduces d^2 evidence coordinates to rd; projection tests retain aligned noncentrality and lower the null degrees of freedom. An arbitrary high-dimensional learned projection from the same noisy z need not have these properties.

See [RECURSIVE_FOG.md](RECURSIVE_FOG.md) for an isolated homogeneous-noise testing lower bound and independent-anchor separation; [RECURSIVE_DISCOVERY.md](RECURSIVE_DISCOVERY.md) and [COLLECTIVE_ABSTRACTION.md](COLLECTIVE_ABSTRACTION.md) for restricted recursive examples. Propagation thresholds concern the ability to learn new latent directions from shared evidence, not a theorem about gradient descent reaching a global optimum. The full joint learner can exploit the same shared information.

## A4. Trajectory noise is an interface to Strand B

Given an orthonormal feature basis U with k columns in R^d, optimize coefficients a with w=Ua. For Euclidean gradient flow, dw/dt=-P grad L(w), P=UU^T. For a zero-mean gradient error epsilon with conditional covariance Sigma, the one-step mean squared perturbation (before multiplication by learning rate squared) is tr(P Sigma P)=tr(P Sigma), versus tr(Sigma). For isotropic Sigma=sigma_g^2 I, this is k sigma_g^2 vs d sigma_g^2; RMS ratio sqrt(k/d). Condition on an independently established basis and current state with the stated covariance; reusing the same noise to choose U can invalidate the k/d result. An orthogonal projection is nonexpansive for each vector but may also discard signal. General nonlinear feature manifolds require local tangent metrics and curvature accounting.

This is a local perturbation guarantee, not a global convergence or generalisation theorem. Multi-step stability requires assumptions on curvature, step sizes and dependence of the errors. In the isotropic quadratic example in [OPTIMISATION_TRACTABILITY.md](OPTIMISATION_TRACTABILITY.md), the entire fixed-basis trajectory is explicit. Retain feature identities with plastic weights, revisable upon independently supported residual evidence.

## Status

The probability bounds and power-law formulas here are analytical derivations, not claimed machine-checked. The Gaussian projection identity is elementary under stated assumptions. Existing Fog.lean proves deterministic unequal-variance ranking statements, not this catalogue theorem. The intended new formalization separates conditional probability/union-bound and catalogue arithmetic from the structural-learning theorems. No universal superiority over same-data regularised holistic learning is established.
