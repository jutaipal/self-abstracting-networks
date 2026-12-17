# Compositional transfer on an incomplete context graph

17 December 2026. Follow-up to EFFICIENCY_TRANSFER.md. A restricted
linear compositional model, with unknown context coefficients and
potentially revised feature directions. The context graph and additive
composition law are supplied. This is not a theorem that an arbitrary
neural learner can discover a correct composition law.

## 1. Which unseen combinations are identifiable?

Let a context be a pair (a,b) from two sets of TF states. Its residual
coefficient vector is beta_ab = p_a + q_b in R^d. Replace q_b by -q_b
as a node potential so each observed edge is a difference. Let H be
the oriented incidence matrix of the observed bipartite graph, with
one row per observed edge, and theta the node potentials. Then each
coordinate of the edge observation is H theta plus noise. For a
held-out pair write h=e_a-e_b in the oriented convention.

**Identifiability theorem.** The target h^T theta is determined by
the noiseless source edges H theta if and only if the endpoints a,b
are connected in the source graph.

Proof. If connected, sum the signed observed edge differences along
a path: intermediate potentials cancel and give theta_a-theta_b.
If disconnected, add an arbitrary common offset to every potential
in a's component. Every source edge is unchanged but the target
changes. No predictor using source edges alone can distinguish these
two truths; without a bounded prior the worst-case squared error
is unbounded. This argument concerns the specified additive model.
An independent private target interaction is not identified even
when the graph is connected.

## 2. Noise and the cost of generalising to a new combination

Suppose the source observations are W=H theta+epsilon with independent
Gaussian noise variance sigma_e^2, equal across edges for now.
An unbiased linear estimate of h^T theta is a^T W iff H^T a=h.
Its variance is sigma_e^2 ||a||^2. The minimum over all such flows
is attained at a=H (H^T H)^+ h. Indeed, let L=H^T H. Connectivity
implies h belongs to range(L), so H^T a=LL^+h=h. For every other
solution a+v, H^T v=0, hence a^T v=0 and ||a+v||²>=||a||².
Its squared norm is h^T L^+ h, the effective resistance R_ab
between the endpoints in a unit-resistance graph. This proves the
best linear unbiased estimator variance sigma_e² R_ab. Under the
Gaussian model it is also the least-squares contrast variance;
no universal lower bound on biased/shrinkage estimators is asserted.

If only a single source path of length l is used, the variance is
l*sigma_e². Parallel routes reduce the minimum flow energy, since
old flows can be extended by zeros when edges are added. Weighted
edge noise gives the same minimization with a^T Sigma a and weighted
L=H^T Sigma^-1 H (for positive diagonal Sigma).

## 3. Combining learned computational primitives with composition

Condition on an orthonormal rank-r template U learned independently
of the edge-noise sample used for fitting the contrast. Let the true
target vector be beta=h^T theta in vector notation. Fit the source
composition law in each projected coordinate U^T W. For whitened
target inputs, the resulting zero-shot excess prediction risk is

    R_shared = q + r sigma_e² R_ab,
    q=||(I-UU^T) beta||².

Full-coordinate graph least squares has risk d sigma_e² R_ab.
The shared learner is better exactly when

    q < (d-r) sigma_e² R_ab.

This follows by orthogonal decomposition; the r projected noises
are independent unit-coordinate Gaussians scaled by sigma_e.
There is no transfer advantage if the source graph is disconnected
without extra information. If the target includes a private term,
the formula requires accounting for the full bias, including its
component inside U; the displayed q expression alone is then
insufficient. This is a sharper condition than just requiring a
low rank: the representation must retain the *compositional*
target signal. The comparison is conditional on an independent U;
same-source PCA followed by fitting has a different risk and is
evaluated empirically below.

With exact shared structure and a target calibration experiment
giving independent coefficient observations of variance sigma_t²/n
per retained coordinate, combining the independent source contrast
and target estimate by inverse variance weighting has variance

    v_post = 1/(1/(sigma_e² R_ab)+n/sigma_t²)

per coordinate. Thus r*v_post is its excess risk. To reach epsilon>0,
the real-valued requirement is

    n >= max(0, sigma_t²*(r/epsilon-1/(sigma_e² R_ab))).

This last formula is for isotropic Gaussian coefficient observations,
not general random-design target regression. In the latter case use
the actual target Gram matrix or the OLS result in EFFICIENCY_TRANSFER.
Source costs and representation fitting costs must be counted
separately. If a correct source law already reaches the threshold,
zero target observations suffice.

## 4. Falsifiable experiment

The graph alone is a conventional compositional model; a strong
baseline must exploit it too. Compare an identical source graph
and target adaptation with (i) a frozen rank-r bank of old single
context features, (ii) a revised rank-r bank learned from the
source interaction residuals, (iii) ordinary PCA of those residuals
(which is identical to (ii) here), and (iv) full source graph ridge
with isotropic or empirically learned covariance. Test held-out
edges, no target observations for source fitting, include a case
where the old bank remains correct and cases where it is wrong.
Also include full target-only ridge and an unrestricted residual
path. Use a prespecified target error and charge source data.

The underlying hypotheses are conditional, not universal: a
revised representation can reduce bias on unseen combinations
relative to an outdated frozen bank; a conventional learner that
makes the same update should tie it. Shared structure cannot infer
an independent new interaction. The next step beyond this model
is to infer whether the composition law itself holds, to learn
overlapping rules with non-additive interactions, and to certify
a revision from independent measurements. No claim about actual
TF combinations or biological expression follows yet.

The graph proof, Gaussian variance calculation and inverse-variance
argument are analytical. Lean certificates cover deterministic path
telescoping, flow orthogonality and the risk/sample inequalities.
