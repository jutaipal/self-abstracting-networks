# Strand B — optimisation tractability and anchored learning

## Question

Given an identifiable and sufficiently supported feature, can the specified learning algorithm actually reach a good solution in its parameterisation, within its initialization, permitted moves and resource budget? Optimisation is distinct from statistical power. A global solution may be statistically satisfactory and still inaccessible to a local gradient trajectory. Conversely, reaching a global empirical optimum does not establish generalisation.

The scalar loss has a high-dimensional gradient, not just one scalar direction value. Its local vector field specifies a trajectory, but does not inherently identify genuine computational identities, remove sampling noise or provide coordinated finite changes to the graph. The research target is a different learning path, not a claim that any scalar loss is inherently incapable of representing the right solution.

## B1. Equal-curvature fog: no stopping time separates signal and noise

Let the empirical loss be L(w)=1/2 ||w-theta-epsilon||^2, theta the genuine coefficient vector, epsilon fixed sampling error. Starting at zero, full-batch gradient flow is

w(t)=(1-exp(-t))(theta+epsilon).

For the same quadratic with discrete gradient descent and step 0<eta<=1, w_t=[1-(1-eta)^t](theta+epsilon). Every iterate scales signal and noise equally. Early stopping changes amplitude but not direction. With epsilon isotropic, covariance tau^2 I, its expected squared norm is d tau^2; at large d with concentration and negligible signal-noise cross term, squared alignment is approximately ||theta||^2/(||theta||^2+d tau^2).

This is a convex example: optimisation of empirical loss is easy, so this is not a local-minimum theorem. It isolates the statistical trajectory-noise issue (Strand A). With a fixed, correct rank-k projector P and the same initialization, projected flow gives w_P(t)=(1-exp(-t)) P(theta+epsilon). Conditional on an independent P, expected squared trajectory error relative to noiseless projected flow is (1-exp(-t))^2 k tau^2 rather than (1-exp(-t))^2 d tau^2. If theta is in range(P), the noiseless path is identical. For discrete GD replace 1-exp(-t) by 1-(1-eta)^t. This is an exact full-trajectory stability result in the specified quadratic, not arbitrary neural dynamics. If a same-data regularised holistic method recovers the same subspace, it can obtain the same benefit.

## B2. Regularised three-factor structural trap (population, no sampling noise)

Represent one genuine computation by three trainable scalar factors a,b,c and effective response w=abc. For target amplitude s>0 and lambda>0 define

L_s(a,b,c)=1/2(s-abc)^2+lambda/2(a^2+b^2+c^2).

At the origin L_s=s^2/2, gradient zero, Hessian lambda I: a strict local minimum. More explicitly with R=sqrt(a^2+b^2+c^2), |abc|<=R^3/(3 sqrt(3)) by AM-GM, hence

L_s-L_s(0) >= R^2 [lambda/2-sR/(3 sqrt(3))] > 0

for 0<R<3 sqrt(3) lambda/(2s). This proves a genuine full-dimensional local minimum, unlike a one-swap discrete trap. A lower objective value is attainable at a=b=c=s^(1/3) whenever s^(4/3)>3 lambda. At s=1, lambda=.1, L(0)=.5 and L(1,1,1)=.15. This candidate need not be the global minimizer.

Gradient flow obeys da/dt=(s-abc)bc-lambda a, and analogously for b,c. Along the symmetric positive initialization a=b=c=r, symmetry is invariant and

dr/dt = r [sr-r^4-lambda].

For 0<r_0<lambda/s, r decreases toward zero. In fact dr/dt <= -(lambda-sr_0)r while in this interval, giving exponential convergence. For discrete GD, if additionally r_0<=s^(1/3) and 0<eta lambda<=1, the update r_+=r[1-eta lambda+eta r(s-r^3)] stays nonnegative and is <=[1-eta(lambda-sr_0)]r, a contraction (zero may be reached directly).

An open basin also exists without symmetric initialization. Set p=abc. Along full gradient flow,

d(R^2)/dt = 6(s-p)p-2 lambda R^2
          <= 2R^2(sR/sqrt(3)-lambda).

For R_0<sqrt(3)lambda/s this gives exponential decay of R^2, with rate at least 2(lambda-s R_0/sqrt(3)), since R cannot grow out of the ball. Thus this is not merely failure at exact zero or on a measure-zero symmetric path. Smooth polynomial vector field and the bounded invariant ball ensure continued flow. This is a sufficient basin, not the exact basin boundary.

## B3. Same-objective comparison — no statistical sleight of hand

For fixed effective w, AM-GM gives min_{abc=w}(a^2+b^2+c^2)=3|w|^(2/3); equality at balanced magnitudes |w|^(1/3) with suitable signs. Hence minimising the very same regularised objective over factors is equivalent globally to

J_s(w)=1/2(s-w)^2+(3 lambda/2)|w|^(2/3).

The reduced objective still has a local minimum at zero (the nonconvex penalty has a cusp). Simply expressing w as one feature weight and running infinitesimal gradient descent does not automatically escape it. Replacing this induced penalty by ordinary L2 on w changes the objective and cannot establish a same-objective optimisation advantage.

A feature-first proposal may instead estimate s from the same observations and propose the complete computation with w=s (balanced factors), then evaluate the original objective. In this known-feature example, whenever s^(4/3)>3 lambda this single coordinated finite proposal beats the trapped zero solution, with no extra data and no change of objective. Jointly refine after accepting. An exact one-dimensional minimisation of J_s also escapes when a better global point exists. In an unknown-feature network, identifying that complete computation and controlling its search cost/error are additional problems; this toy example is not an algorithm that discovers arbitrary feature identities. Multiple starts, different initialisations, different parameterisations, nonlocal search and other conventional methods may solve it. The claim is relative to a particular local optimiser and basin, not all regularised learning.

## B4. Long-tailed strengths and the regularisation barrier

If s_j=A j^(-alpha) is positive response amplitude, the sufficient symmetric trapping radius lambda/s_j=(lambda/A) j^alpha increases for weaker mechanisms. But the existence of a useful same-objective solution must be checked separately: the simple lower-value candidate in B2 is certified only when s_j^(4/3)>3 lambda. For very weak features the regularised global optimum itself can prefer zero; no optimisation method should be expected to recover those under this objective. Do not conflate a statistical miss, an objective-induced omission and an optimisation trap. Compare only supported features for which the objective favours inclusion, or explicitly distinguish changes to the objective.

## B5. Existing structural theory and next test

[Structural.lean](SelfAbstraction/Structural.lean) proves an exact one-swap proxy trap and improvement by temporary expansion in a supplied dictionary. [Memory.lean](SelfAbstraction/Memory.lean) establishes sufficient-statistic loss equality; [Reconstruction.lean](SelfAbstraction/Reconstruction.lean) concerns structural/evidence reconstruction certificates. Read those with their assumptions. A one-swap trap is not a continuous gradient local minimum; B2 adds the latter for a different toy model. [Fog.lean](SelfAbstraction/Fog.lean) proves a raw-loss greedy ranking failure under unequal variances, a bridge between statistical evidence and algorithmic restrictions, not a general neural-gradient theorem.

The decisive next benchmark is a long-tailed family of unknown linear/nonlinear computations with independent supported particulars. Compare same-data, same-effective-function-class and same-regularised-objective holistic local optimization (including noise-aware strong baselines, restarts), features-first with finite feature proposals, and recursive self-abstraction with reversible graph expansion. Report objective gaps where a certified optimum is available, IID risk, conditional detection power, basin/initialisation dependence, compute and feature recovery separately. An improvement in representation stability alone does not establish better global optimisation.

## Status

B1–B4 are analytical proofs/derivations, not yet machine-checked. No new simulations were run. The next Lean task is to certify the three-factor local loss inequality, same-objective balanced factor reduction and descent/contraction bounds; the continuous ODE convergence requires a separate analytic formalization. The existing formal theory is preserved unchanged.

## B6. Exact global inclusion threshold, distinct from optimisation failure

A stronger certificate than the sufficient fit-to-s test in B2 is available. Put lambda=t^4, t>0, p=abc. For ab>=0,

p^2+t^4(a^2+b^2+c^2)-4t^3 p
  = (t^2 a-t^2 b)^2 + (p-t^2 c)^2 + 2t^2 ab(c-t)^2 >= 0.

If ab<0, simultaneously flip a and c: p, the squared norm and the objective are unchanged and the new ab is nonnegative. Thus the inequality holds for every real triple. For p>=0 and 0<=s<=2t^3,

2[L_s(a,b,c)-L_s(0)] >= 2(2t^3-s)p >= 0.

For p<0 nonnegative s gives the same conclusion directly from the loss expansion. Conversely, at a=b=c=t,

L_s(0)-L_s(t,t,t)=t^3(s-2t^3).

Therefore **zero is a global minimizer if and only if s<=2 lambda^(3/4)** (s>=0, lambda>0). At equality zero and the nonzero proposal tie. Above the cutoff, a strictly better nonzero solution exists; this says nothing about its exact coefficient or how many local minima there are. Coercivity ensures a global minimizer exists. The origin nevertheless remains a strict local minimum for all positive lambda.

The region of genuine optimisation failure contains the simultaneous inequalities

2 lambda^(3/4) < s < lambda/r_0,

where the upper bound ensures symmetric gradient flow from r_0>0 decreases to zero. The interval is nonempty whenever r_0<lambda^(1/4)/2. This is an exact objective-inclusion threshold paired with a sufficient (not necessary) trapping condition. It separates omission because of regularization from omission because of an algorithmic basin. At power-law amplitude s_j=A j^(-alpha), there may be a band of weak but objective-favoured computations that the local learning path misses. Its width depends on lambda, initialization and alpha. Do not interpret the symmetric radius as the exact full-space basin boundary. A coordinated proposal r=t escapes without changing the objective or using additional observations.

Lean: Tractability.lean, four_term_certificate, global_zero_optimal, proposal_gap, optimisation_not_objective_failure, together with balanced_above_threshold and local_gap. These algebraic certificates are subject to successful CI; the derivative/flow interpretation and generalisation to unknown feature identities remain analytical/open.
