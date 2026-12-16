# Recursive discovery through otherwise invisible computations

## Status and scope

Analytical separation theorem for a deliberately specified Gaussian statistical-memory experiment. The sharing topology (a chain) and endpoint dimensions are supplied, but every latent direction is unknown. The isolated comparator is restricted to deciding whether each edge is present using only its own observations. A joint learner given the full chain, such as a joint likelihood or factorization method, is NOT covered by the lower bound. This strengthens the earlier isolated-vector lower bound by making the new feature itself a *new reusable direction* for the next discovery. It is not a theorem of superiority over all holistic neural learning. The deterministic algebraic certificates in Discovery.lean are separate from the probability derivation below.

## 1. An unknown rank-one computation can be statistically invisible

For an m x n observation matrix Y, test H0: Y=Z against H1: Y=sqrt(lambda) u v^T + Z, where the entries of Z are independent N(0,1), and u,v are independent uniform normalized Rademacher vectors in dimensions m,n. Both directions are hidden. Let P be the null law and Q the mixture alternative. Write A=u^T u' and B=v^T v' for independent copies. The likelihood-ratio second moment is E_P[(dQ/dP)^2]=E exp(lambda A B).

For fixed A, B is a mean of n independent signs. E exp(lambda A B) <= exp(lambda^2 A^2/(2n)) by cosh(x)<=exp(x^2/2). To average over A use an independent standard Gaussian H and the Gaussian integral identity exp(t A^2/2)=E_H exp(sqrt(t) A H). A is likewise 1/m-subgaussian, so

E exp(lambda A B) <= E_H exp(lambda^2 H^2/(2mn))
                    = (1-lambda^2/(mn))^(-1/2),

provided lambda^2<mn. Thus, writing delta=lambda^2/(mn),

chi^2(Q||P) <= (1-delta)^(-1/2)-1,
average power <= alpha + 0.5 sqrt((1-delta)^(-1/2)-1).

This is a valid mixture average (and hence a worst-direction upper bound), not a pointwise upper bound for every possible planted direction. It holds for every level-alpha test of the isolated matrix, including unlimited computation. For lambda=o(sqrt(mn)), the average power tends to alpha. Independent repeated matrices are equivalent for this test to one standardized average with total noncentrality; use total lambda if giving the isolated learner both discovery and confirmation matrices.

## 2. A learned abstraction makes the new endpoint discoverable

If an independently learned unit direction uhat has alignment a=(u^T uhat)^2, query

q=Y^T uhat = sqrt(lambda)(u^T uhat) v + g,

where g~N(0,I_n), conditional on the upstream estimate. Normalize q to propose vhat. The distribution of its squared alignment b with v is exactly

b=(sqrt(lambda a)+G)^2/[(sqrt(lambda a)+G)^2+Qperp],

in law, where G~N(0,1), Qperp~chi-square(n-1), independent (orient sign for this distribution). If lambda=c*n and n grows, b concentrates around ca/(1+ca) for c fixed. If c tends to infinity and a is bounded below, b tends to one: the parallel signal dominates the noise norm.

The proposed computation is not accepted just because this data-dependent direction was found. On a *separate* independent matrix Y_confirm with the same mean and noise, compute T=uhat^T Y_confirm vhat. Under an absent edge and conditional on the discovery matrices and directions, T~N(0,1). Under the true edge its conditional mean has magnitude sqrt(lambda*a*b). A two-sided threshold sqrt(2 log(2L/alpha)) for L candidate edges gives familywise false acceptance probability <=alpha by Chernoff and union bound. This is valid for the fixed candidate family and independent confirmation; it does not permit reusing that confirmation to select additional hypotheses. Acceptance can be deferred until all proposals have been generated from discovery only; do not use confirmation to generate further directions. If a confirmed edge is absent the downstream guarantees need not hold.

The separation window is lambda=c*n and delta=c^2*n/m << 1. A wide upstream space and a narrower downstream space make the entire isolated matrix statistically invisible while permitting strong recovery of the downstream direction when queried with the upstream abstraction.

## 3. A fixed-depth hierarchy with a rigorous separation

Fix any finite depth L>=1. As D tends to infinity through positive integers, take

d_j = D^(L+1-j), j=0,...,L,
lambda_j = d_j D^(1/4), j=0,...,L.

All hidden unit directions u_j are independently uniform normalized Rademacher vectors of their respective dimension. A strong anchor W=sqrt(lambda_0)u_0+g_0 is available. For each edge j>=1, there are two independent noisy matrices of size d_(j-1) x d_j, each with mean sqrt(lambda_j) u_(j-1)u_j^T and independent standard Gaussian noise. Matrices and anchor noises are independent conditional on the hidden directions. The same matrices are available to both procedures. The model stipulates Gaussian evidence coordinates, not raw neural-network training examples.

Isolated discovery: even if both matrices for each edge are used, the total noncentrality is 2 lambda_j. The corresponding delta_j=4 lambda_j^2/(d_(j-1)d_j)=4/sqrt(D) ->0. Set an edge-local size bound alpha_D/L with alpha_D=1/D. The preceding mixture bound implies that the expected number of edges discovered tends to zero, because L is fixed. By Markov, the probability of even one discovery tends to zero. This statement is about each edge-local presence test that uses only its two matrices, no upstream anchor or cross-edge sharing; it is not a bound for joint tests of the whole observation collection.

Recursive discovery: normalize W to get uhat_0. Since lambda_0/d_0=D^(1/4)->infinity, its squared alignment tends to one in probability. For each j in order, use the independent discovery matrix to query along uhat_(j-1), normalize to uhat_j and store that direction as a new abstraction. Conditional on previous directions and the truth, the projected noise is standard Gaussian. By induction for fixed L, every squared alignment tends to one in probability: on upstream alignment >=1/2, the parallel signal is at least sqrt(lambda_j/2), while the orthogonal noise norm is O_P(sqrt(d_j)), and lambda_j/d_j->infinity. The parallel noise is O_P(1). Every edge is proposed; independently confirm each using its second matrix, threshold sqrt(2 log(2LD)). All true confirmation means have magnitude (1-o_P(1))*sqrt(lambda_j), growing faster than the threshold. All L edges pass with probability tending to one; if absent edges are included, the probability of any false acceptance is <=1/D. For a broken chain the true-edge recovery claim does not apply.

Thus each edge is individually undetectable at controlled false-positive probability, yet a sequential feature-first learner recovers every unknown direction up to sign, and independently confirms every computation, with probability tending to one. The discovered endpoint of one edge is the abstraction that makes the next edge accessible. No new information is created; all joint information was present in the supplied observations. The comparison does not establish a fixed-memory or fixed-compute advantage over joint estimation, and a known chain with geometrically decreasing dimensions is a restricted constructive example, not a model of arbitrary neural graphs.

For equal-sized spaces there is also a weaker finite-depth separation: take every d_j=d, lambda_j=d^(1-epsilon), strong anchor, 0<epsilon<1/(2L). Then isolated delta ->0. Recursive normalized queries have squared alignment of order d^(-j epsilon) by Gaussian concentration for fixed j; the confirmation mean is of order d^(1/2-j epsilon), so confirmation power tends to one. This does NOT recover the new directions at nonvanishing cosine; it yields reproducible but progressively weaker directions. Treat the descending-dimension construction as the stronger recovery theorem. Neither construction proves a universal critical threshold for cyclic or adaptively learned sharing graphs.

## 4. Prediction-risk interpretation (population, conditional on recovery)

Use a separate idealized prediction problem: disjoint supplied contexts j with independent whitened inputs x,z of the corresponding endpoint dimensions and response beta_j (u_(j-1)^T x)(u_j^T z)+noise. Let w_j=p_j beta_j^2 be the population importance of edge j. The best scalar coefficient on the learned rank-one predictor (uhat_(j-1)^T x)(uhat_j^T z) is beta_j times the product of signed cosines, by E[(u^T x)(v^T x)]=u^T v. Hence the residual population excess risk of this context is w_j(1-a_(j-1)*a_j). Omitting the edge costs w_j. If every alignment >=eta, the total excess due to direction error is bounded by (1-eta^2) sum_j w_j. These are population-optimal coefficients, not a finite-sample estimation guarantee. For the fixed-depth construction, the fraction of the omitted-mechanism risk remaining tends to zero in probability for any nonnegative weights with positive sum, including long-tailed ones. The isolated learner omits all edges with high probability; the recursive learner recovers the directions and can then jointly refit. No claim that the Gaussian matrix observations are exactly sufficient statistics of the separate prediction experiment.

This is an explicit combination of invisible isolated mechanisms, learned shared abstractions, recursive discovery, and downstream risk improvement. It complements (rather than replaces) the earlier raw SSE ranking counterexample and the discrete proxy trap. To escape a trapped graph, use the earlier Reconstruction.lean identity once a lower-risk destination is supported. There is not yet a theorem that a general holistic learner sharing the same data cannot find it; a joint factorization or message-passing learner is a necessary comparator.

## 5. Lean and numerical checks

Discovery.lean contains the rectangular signal window inequality, deterministic alignment good-event certificate, bilinear population risk bound given the alignment identity, and composition with the deterministic scalar propagation invariant. The probabilistic Gaussian-mixture bounds, concentration and asymptotic recovery are analytical derivations, not machine-checked. Earlier Propagation and Reconstruction sources initially failed CI due to noncomputable real definitions and proof elaboration; see repair commit a8a3fae and subsequent build status.

The closest prior-art areas are Gaussian sequence minimax detection, rectangular spiked-matrix models, matched filtering, multitask learning and belief propagation. No priority claim for the moment bound, transfer, or message passing. What remains to establish is discovery of the actual sharing topology and abstraction hierarchy, not only propagation through a known chain, with independent evidence accounting and a matched joint-learning control.

## 6. Unknown sharing assignments and private mechanisms

The chain above supplies the identity of the parent at every edge. Remove that assumption as follows. Fix L layers and a finite number B of candidate primitives in each layer, with the same descending dimensions and lambda_j as in Section 3. Each first-layer direction has a strong anchor observation. Every true edge in layer j has its own unknown child direction v and an unknown parent index p among the previous layer's primitives. The distinct latent directions at each layer are independent normalized Rademacher vectors. The parent assignments can be arbitrary fixed indices; one parent may have several children. Layer membership and the list of candidate matrices are supplied, not the parent assignments or latent directions. All edge noise is independent conditional on the directions. Each active child has exactly one parent; this is not a general compositional DAG.

On the discovery split alone, query each candidate matrix Y along each previously recovered unit direction uhat_k. Rank the parent hypotheses by S_k=||Y^T uhat_k||². Choose the maximum if it exceeds n D^(1/8), otherwise record an unresolved edge, not a disproven feature. Here D=m/n is the known dimension ratio, lambda=n D^(1/4). Normalize the winning query to propose the new child direction. Confirm fixed proposals using the independent second matrix, with the same two-sided familywise threshold as Section 3 (replace L by the total fixed number of candidate edges).

Induction: assuming all previous directions have squared alignment tending to one, correct-query S_p/lambda -> 1 in probability. Indeed the signal norm /sqrt(lambda) tends to one and the projected noise norm /sqrt(lambda)=O_P(sqrt(n/lambda))->0. For k != p, the true directions u_k,u_p are asymptotically orthogonal (E[(u_k^T u_p)^2]=1/m). Since uhat_k is consistent up to sign, |u_p^T uhat_k| ->0 in probability; thus S_k/lambda ->0. The number of candidate parents is fixed. Consequently the unique correct query wins with probability tending to one, and its norm exceeds n D^(1/8) because the threshold/lambda=D^(-1/8)->0. The normalized correct query again recovers the new direction up to sign, by the same Gaussian argument. Induct over all L finite layers. Independent confirmation rejects absent edges at the stated familywise error rate. Every true parent-child assignment is selected and confirmed with probability tending to one under the stated model. A nonzero matrix with a misassigned parent is not the same null as an absent edge; assignment consistency comes from the norm separation, not the confirmation p-value. If a layer is unresolved, descendants do not automatically satisfy the induction assumptions.

Private control: let an edge have a parent u_private independent of *all* available upstream directions and their estimates, with the same lambda. Conditional on a fixed candidate uhat_k, E[(u_private^T uhat_k)^2]=1/m; the finite set of squared overlaps is O_P(1/m). Hence the signal norm squared in each query is O_P(lambda/m)=O_P(D^(-3/4)); noise norm squared is O_P(n). All query energies are O_P(n), so the threshold n D^(1/8) rejects sharing with high probability. The same is true for a null matrix. This deliberately does not establish absence of the private computation: keep its evidence and allow a separate private search, more data, or a new anchor. The unshared rank-one computation is still below the isolated detection threshold, so no algorithm restricted to its observations is guaranteed to recover it at controlled size. Supplying a private residual path does not magically create information. Correct abstraction requires the option not to share.

This is now a constructive recursive discovery theorem with unknown directions and unknown parent assignment in a fixed-depth layered one-parent graph. It explicitly distinguishes a shared computational principle from its independent exceptions. Its asymptotic success relies on strongly separated dimensions, a finite candidate bank and fresh independent matrices. It does not prove autonomous layer discovery, unknown depth, multiple-parent composition, finite-sample neural generalization, or a computational advantage over all joint learners. The norm ranking is ordinary matched subspace testing, and a joint likelihood or factorization learner can use the same information. The next useful extension is a branching network in which *membership of the primitive basis itself* is inferred, rather than a supplied count of candidates, with calibrated rejection of false sharing under near-duplicate directions and finite dimensions.
