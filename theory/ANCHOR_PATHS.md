# Anchor-preserving representation paths

Strand B (optimisation tractability), with a statistical interface to Strand A. Previous SharedTrap and Tractability certificates passed CI at 1b91bb0. New deterministic Lean statements are subject to CI.

## 1. An anchor is a computation, not a frozen parameter

Let A(P) be the vector of selected linear measurements of a prediction matrix P (e.g. conditional responses). An anchor is a supported constraint A(P)=h. This is a deliberately idealized exact constraint; statistical support should normally give a confidence region, not demand exact equality to a noisy estimate. The weights of other features remain plastic. Parameter signs and bases are not themselves observable identities.

For rank-one P=uv^T, positive diagonal anchors u_i v_i=h_i>0 imply u_i and v_i are nonzero and share their sign. Along any continuous path preserving those anchors, every sign is invariant by the intermediate value theorem. The 2^n sign patterns give disconnected regions in factor space (global simultaneous reversal is a gauge symmetry, so at most 2^(n-1) physically distinct relative sign patterns). Any rank-one continuous path reversing an anchored pair must pass through a zero diagonal, losing the entire magnitude h_i of that anchor. If a tolerance epsilon_i<h_i is allowed, the same obstruction remains. This is a topological obstruction to **anchor-preserving** continuous optimisation, not a claim that the unconstrained objective has no descent path.

## 2. A general direct-sum expansion theorem

Take two rank-r0 and rank-r1 factorized predictors P0=U0 V0^T, P1=U1 V1^T with A(P0)=A(P1)=h. Temporarily expand to width r0+r1:

U(t)=[sqrt(1-t) U0, sqrt(t) U1],
V(t)=[sqrt(1-t) V0, sqrt(t) V1], 0<=t<=1.

Then P(t)=(1-t)P0+tP1, A(P(t))=h, and the sum of squared factor Frobenius norms is exactly the same convex interpolation of the endpoint norms. The endpoints have zero inactive blocks, which can be deleted.

For J(P,U,V)=sum_ij w_ij(P_ij-Y_ij)^2/2 + lambda(||U||_F^2+||V||_F^2)/2 with w_ij>=0,

J(t)=(1-t)J(0)+tJ(1)-t(1-t)||P1-P0||_W^2/2.

If J(1)<J(0), every t>0 is strictly better than J(0) while preserving the anchors exactly. The objective is convex along t, but not necessarily monotone; the endpoint can be above an intermediate minimum. The identity also gives a barrier-free chord for any convex output loss with this factor penalty. This is a path existence theorem **given** the better endpoint, not a method for discovering it. It is closely related to convex matrix factorization and mixtures; no general novelty claim. A discrete penalty for width or activation count, nonlinear measurement anchors, tied architectures or nonconvex output losses may invalidate the conclusion. If a rank cost is charged during expansion, the path can again have a barrier.

## 3. One extra coordinate suffices for the sign trap

For rank-one factors u_i,v_i and a subset S of indices, assign e_i=(1,0) outside S and e_i=(cos theta,sin theta) inside S. Replace each row factor by u_i e_i and each column factor by v_i e_i. Every diagonal and every within-group prediction is unchanged; every cross-group prediction is multiplied by cos theta. Norms are unchanged. At theta=pi, S has undergone paired sign reversal, and the second coordinate is zero everywhere. At intermediate angles this is a rank-at-most-two model. Since t=(1-cos theta)/2, the predicted matrix is precisely the chord between the initial and paired-reversed rank-one predictions. For an improving sign reversal it follows that every intermediate point after the start has lower objective than the initial representation. Rank one cannot connect the same endpoints under exact positive diagonal anchors; rank two suffices. This gives a minimal width expansion for a nontrivial sign move (provided the endpoints differ in relative signs).

This explicitly connects particularisation (temporary duplication of a primitive) to re-abstraction (collapse onto a different shared primitive). The move protects established predictions rather than forcing each scalar weight to move uphill against strong features.

## 4. What to learn next

A useful algorithm must find supported anchors, propose better representations using independent evidence for weak residual structure, and control model selection. An anchor can be wrong and should be revisable. A full-data optimizer could use the same path or a spectral/joint solution; path existence does not imply computational superiority. For arbitrary feature graphs, determine which low-cost expansions preserve supported computations and enable previously inaccessible directions. Evaluate width/description cost at the final representation separately from temporary workspace and computation.

Lean: AnchorPaths.lean formalizes the scalar direct-sum/product and norm identities, exact squared-loss identity, weighted finite objective chord and strict improvement, rotation anchors and zero-factor error. The general matrix path follows entrywise and via summation; the continuous IVT obstruction and minimal-width claim are analytical, not yet formal topological proofs.
