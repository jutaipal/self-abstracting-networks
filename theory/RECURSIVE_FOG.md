# From statistical fog to recursive discovery

This extension connects the earlier bounded-search fog theorem to statistical discovery power. Separate three claims: (i) a high-dimensional testing lower bound, (ii) the effect of a separately learned direction, (iii) a dynamical propagation theorem. The first two and the finite-dimensional probability bounds below are analytical, not yet formalized in Lean. Propagation.lean formalizes the algebraic deterministic recurrence and graph envelopes, subject to successful CI. No universal claim against holistic learning.

## 1. A homogeneous-noise fog: a detection separation

Use the Gaussian sequence experiment Y ~ N(theta, I_d), which can describe whitened independent evidence coordinates. Under H0, theta=0. Under H1, theta = sqrt(lambda) u, where u is uniform on {±1/sqrt(d)}^d. lambda is squared signal-to-noise ratio (noncentrality), not the coefficient magnitude. A single unknown direction is hard to identify or even detect when d is large.

Let P be the null law and Q the mixture alternative. For fixed theta the likelihood ratio is exp(theta^T Y - ||theta||²/2). With independent theta,theta' from the prior, E_P[(dQ/dP)^2]=E exp(theta^T theta')=cosh(lambda/d)^d. Thus

chi²(Q||P) = cosh(lambda/d)^d - 1 <= exp(lambda²/(2d)) - 1.

The inequality follows from log cosh(x) <= x²/2 (integrate tanh(x) <= x for x>=0, use evenness). For any test phi(Y) in [0,1] with E_P phi <= alpha, its average power over unknown directions is bounded by

E_Q phi <= alpha + TV(P,Q) <= alpha + (1/2) sqrt(exp(lambda²/(2d))-1).

The TV bound is Cauchy-Schwarz on the likelihood ratio. Consequently some direction has power no greater than this bound. For lambda=o(sqrt(d)), average power cannot exceed alpha+o(1); this is an information-theoretic single-feature testing limitation, not a computational local minimum. It applies to *all* tests based only on Y, even exhaustive algorithms, not just global loss ranking. It does not apply when other observations informative about u are provided.

Now suppose an independent shared anchor provides a unit direction uhat, with signed alignment u^T uhat >= sqrt(a)>0 (if orientation is unknown use a two-sided test). Conditional on the anchor and true direction, z=uhat^T Y ~ N(sqrt(lambda)*u^T uhat,1). The size-alpha one-sided test has power at least 1-Phi(Phi^{-1}(1-alpha)-sqrt(lambda*a)). If a remains bounded below and lambda tends to infinity while lambda=o(sqrt(d)), power tends to one. The same weak feature is essentially invisible from its isolated data yet detectable using the learned shared direction. This is the benefit of shared information, not creating information by rewriting a representation.

### Anchor can itself be discovered, rather than assumed supplied

Take independent anchor observation W~N(sqrt(L)u,I_d) and uhat=W/||W||. If L/d tends to infinity, u^T uhat tends to 1 in probability (Gaussian norm concentration; ||noise||/sqrt(L) -> 0). More economically, L/d -> c_anchor>0 yields squared alignment -> c_anchor/(1+c_anchor), with positive sign with probability ->1. For example use L=d, lambda=d^(1/4). Strong shared anchor and weak target coexist; weak isolated signal cannot be detected reliably, but the projected target test succeeds. The anchor and target data are distinct. A learner given both jointly could achieve the same benefit. This proves a separation between isolated and shared tests, not between all holistic and feature-first learners.

For M weak candidate responses, Bonferroni threshold sqrt(2 log(M/alpha)) controls one-sided Gaussian null error conditional on independently learned anchor(s). If log M=o(lambda) and lambda=o(sqrt(d)), with fixed positive alignment and lambda->infinity, individual true detection tends to one while the isolated mixture bound still applies. Recovering all growing numbers of true features also needs a union bound on misses. For M fixed, expected genuine discoveries increases from at most M(alpha+o(1)) in the isolated experiment to M(1-o(1)) in the shared experiment at the same per-feature alpha. For an overall error target use alpha/M per test. No power is claimed for a feature not sharing the anchor; independent private directions need their own evidence path.

Finite example: d=100,000, lambda=40, alpha=.0005. The isolated average power upper bound is alpha+0.5 sqrt(exp(.008)-1) ≈ .04531. A perfectly aligned anchor gives one-sided power Phi(sqrt(40)-Phi^-1(.9995)) ≈ .9988; alignment a=.5 gives ≈ .8813. This example is a Gaussian model calculation, not a measured network result. Prior art: Gaussian signal detection/minimax mixture bounds, matched filtering, shared representations, and multi-task learning. No novelty claim for these techniques.

## 2. Recursive propagation in the ideal independent-query model

For unknown unit directions u,v, matrix M=beta u v^T+sigma Z/sqrt(n) with iid standard Gaussian noise, query M^T uhat from an independent estimate. Squared alignment a=(u^T uhat)^2 gives the exact next alignment distribution

A'=(sqrt(lambda a)+G)^2 / [(sqrt(lambda a)+G)^2+Q],
lambda=n beta²/sigma², G~N(0,1), Q~chi²_(d-1), independent.

For c=lambda/d fixed, the large-d limit is f_c(a)=ca/(1+ca). In particular 1/f_c(a)=1+c^-1/a for positive c,a. Iterating yields 1/a_t=c^-t/a_0+sum_{j=0}^{t-1} c^-j. At c=1 a_t=1/(t+1/a_0); c<1 decays to zero, c>1 converges to 1-1/c from positive a0. This is a deterministic limiting recurrence, not an assertion of infinite-time convergence at finite d. For heterogeneous layers, choose eta>0 and c_l(1-eta)>=1 at every layer. Since f_c is monotone and f_c(eta)>=eta, alignment stays at least eta indefinitely in the ideal model. Lean: step_mono, step_ge_of_margin, reciprocal_step, positive_fixed_point, scalar_chain_invariant. Closed form and convergence described analytically; not yet formal limit proofs.

### Finite-dimensional, finite-horizon guarantee (analytical)

Assume an incoming alignment a>=eta, lambda/d>=c, with c>1/(1-eta). Choose eps>0 small enough that sqrt(c eta)>eps and

(sqrt(c eta)-eps)^2 / [(sqrt(c eta)-eps)^2+1+eps] >= eta.

Such eps exists by strict margin and continuity. If |G|<=eps sqrt(d) and Q<=(1+eps)d, then A'>=eta. By Chebyshev, P(|G|>eps sqrt(d))<=1/(eps² d). Since E Q=d-1 and Var Q=2(d-1), P(Q>(1+eps)d)<=2/(eps² d). Thus each independent new query has conditional failure probability <=3/(eps² d), uniformly over a>=eta. Over L successive independent layers, failure probability <=min(1,3L/(eps² d)) by a first-failure union bound. Gaussian/chi-square exponential tails improve this crude bound. For fixed L, probability of sustaining the margin tends to one. The chain assumes each next matrix is independent of the estimate used to query it; repeated use of the same noisy memory does not qualify. This establishes a restricted propagation result through unknown continuous directions, not that arbitrary new computational levels can be discovered.

## 3. A graph propagation theorem

Write K_ij=lambda_ij/d_i >=0, and define F_i(a)=(Ka)_i/[1+(Ka)_i]. This is the deterministic independent-message approximation. Suppose K has an eigenpair Kv=r v with 0<v_i<=1 (e.g. normalized positive Perron vector of an irreducible nonnegative matrix). For a>=t v componentwise, t>=0 and r>=0,

F_i(a)>= f_r(t) v_i.

Proof: (Ka)_i>=rt v_i, the map x/(1+x) is monotone, and rt v_i/(1+rt v_i)>=rt v_i/(1+rt)=f_r(t)v_i. For r>1 choose 0<eta<=1-1/r and a0>=eta v. Since f_r(eta)>=eta, induction gives a_n>=eta v at every iteration. In fact the scalar iterates from t0=min_i a0_i/v_i form a lower envelope. Conversely if 0<=a0<=t v, F(a)<=Ka gives 0<=a_n<=t r^n v; for 0<=r<1 this vanishes. The critical case r=1 is not classified by the upper bound. These are theorems for the explicit deterministic map, conditional on a supplied eigenpair; Perron-Frobenius existence, critical convergence, stochastic graph limits and validity of independent-message approximation on cyclic graphs remain separate. Lean: network_lower, network_invariant, network_upper, network_geometric_upper. In reducible graphs a positive eigenvector need not exist; seed reachability matters. Closely related to existing saturating network dynamics and belief-propagation thresholds.

## 4. How this relates to a self-abstracting learner

A constructive scheme would retain broad statistical memory, discover strong anchors, query weak contexts in their supported subspace, confirm genuinely new directions using independent evidence, then use the new directions as anchors and jointly reconstruct the graph. The isolated detection lower bound explains why searching a weak context without shared structure can fail even for ideal tests. The scalar/graph margin describes when information can propagate if the sharing relation is correct. The previous formal fog and structural trap theorems give distinct barriers to loss-ranked graph search and the exact expansion/rewrite escape. To combine these into a full theorem one must specify how the learner discovers the sharing graph and chooses hypotheses, count all adaptive comparisons, protect private mechanisms, and compare with an estimator given the same joint data (e.g. ALS, likelihood or message passing). No theorem here shows autonomous recursive abstraction surpassing the best holistic joint learner.

## Verification

Previous modules at bf39d15 passed GitHub Actions run 49789210546. The new deterministic Propagation.lean results require the new CI run. No added axioms or sorry. Statistical testing lower bound, Gaussian limit, and finite-horizon probability derivation are mathematical notes, not machine-checked probability results.

## 5. General function-space reconstruction and robustness

The earlier rational proxy example demonstrates a particular escape. For any two predictors f,g and nonnegative observation weights w, squared loss L obeys the exact identity

L((1-t)f+t g)=(1-t)L(f)+t L(g)-t(1-t)||f-g||²_w.

Hence if L(g)<L(f), every point of this path with 0<t<=1 improves on the old graph. This does not assert monotonically decreasing loss between arbitrary interior points: if g is not a least-squares endpoint, the path can overshoot. When g is an expanded-space least-squares fit, f belongs to that space, and the residual y-g is orthogonal to f-g, the identity strengthens to

L((1-t)f+t g)=L(g)+(1-t)²||f-g||²_w.

Now loss decreases monotonically throughout the path. The old and new graphs can be evaluated in parallel before deleting the obsolete graph. These are function-space rewrites, not interpolation in parameter space. Extra working graph capacity is required; a complexity-penalized objective may increase in the interior. If the destination graph has no greater complexity and lower risk, the final penalized objective improves for any nonnegative penalty.

A structural trap is robust to finite errors: if each alternative has population risk at least old risk + gap, and both estimated support risks differ from their corresponding population risks by at most eps, then the estimated alternative still has higher risk whenever 2 eps < gap. In the rational example the minimum one-swap gap is 1/2-2/11=7/22, so eps<7/44 suffices. A validation certificate can accept a coordinated rewrite if an independently valid upper risk bound for the candidate lies below the lower risk bound for the incumbent; use simultaneous confidence bounds or valid adaptive inference if many candidates are evaluated. The deterministic inequality itself does not construct those intervals. Reconstruction.lean formalizes the finite weighted-loss identity, strict improvement, orthogonal refit path, robust order and interval-based acceptance (including a known complexity charge). This generalizes the earlier special four-feature escape to arbitrary finite prediction vectors. It does not show that candidate g is discoverable or that the temporary expansion is computationally tractable.
