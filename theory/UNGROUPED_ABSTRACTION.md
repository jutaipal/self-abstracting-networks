# Ungrouped collective abstraction and discovery capacity

2026-12-16. Extension of [COLLECTIVE_ABSTRACTION.md](COLLECTIVE_ABSTRACTION.md) and [RECURSIVE_DISCOVERY.md](RECURSIVE_DISCOVERY.md). Removes supplied group membership for estimation of a shared **subspace**, not identification of its individual basis directions. Stage order and an initial parent subspace remain supplied. No claim of a new spectral estimator or superiority over all joint learners.

## Analytical separation (restricted model)

For M independent d-by-d observations Y_i = sqrt(lambda_i) u_i v_{g(i)}^T + Z_i, let Z_i have independent standard normal entries. Let the parent vectors belong to a fixed-rank subspace, with an independently estimated orthonormal basis Uhat of rank r, and let v_j be k orthonormal unknown child vectors. The unknown assignments g(i) need not be supplied. Write X_i=Y_i^T Uhat and concatenate X=[X_1,...,X_M]. Conditional on all latent directions and upstream estimates, X=S+E where E has iid N(0,1) entries and S contains the projected mean. The expectation of C=XX^T-Mr I_d is

    E C = sum_i lambda_i ||Uhat^T u_i||^2 v_{g(i)} v_{g(i)}^T.

Thus its range is the child subspace if every child has positive aggregate support. A covariance-based learner needs no group labels. This determines the subspace, not the primitive basis in general; rotations inside degenerate eigenspaces are not identifiable by this covariance alone.

For a clean asymptotic example assume fixed positive r,k, M=d, lambda_i=d^(1/4) for active observations, at least cM observations per child for fixed c>0, bounded-below parent squared alignment, unit parent vectors, and remaining observations pure null. No private directions in this theorem. Each nonzero eigenvalue of SS^T is Theta(d^(5/4)); ||S||=O(d^(5/8)). Since ||E||=O_P(sqrt(d)) for Mr=Theta(d), the cross terms have norm O_P(d^(9/8)) and ||EE^T-Mr I||=O_P(d). By the spectral gap and Davis-Kahan, the top-k subspace projector converges in operator norm to the true child projector. Rank can also be selected without k: count singular values of X above sqrt(Mr)+sqrt(d)+sqrt(2 log d). The Gaussian operator norm tail and rank-k singular value interlacing bound extra singular values with probability at least 1-1/d, and the k signal singular values dominate that threshold asymptotically. This proof assumes clean low-rank signal; diffuse private contamination requires its own spectral perturbation bounds.

For an isolated active edge, even supply its exact parent direction u_i. Its informative projection is a Gaussian vector with mean sqrt(lambda) v, where the marginal child direction is uniform on the unit sphere (e.g. a column of a Haar orthogonal frame). Under the prior mixture, the likelihood-ratio second moment against pure noise is E exp(lambda v^T v'), where v' is independent. The spherical inner product has even moments (2j-1)!!/[d(d+2)...(d+2j-2)] <= (2j-1)!!/d^j, so its moment generating function is <= exp(lambda^2/(2d)). Consequently chi-square divergence tends to zero for lambda=o(sqrt(d)), and every isolated level-alpha test has prior-average power <= alpha+o(1). A fixed number of independent repeats only multiplies lambda by a constant. This is not a bound against an all-data joint learner.

For confirmation, use an independent observation Y_i' for each candidate and T_i=||Vhat^T Y_i'^T Uhat||_F^2, where Vhat is learned on discovery data. Conditional on discovery and latent parameters, a true zero edge has exact chi-square(r khat) law and active edges have noncentrality lambda_i ||Uhat^T u_i||^2 ||Vhat^T v_{g(i)}||^2. The latter is Theta(d^(1/4)) under the alignment assumptions. Even a Bonferroni threshold for M=d tests at fixed familywise alpha is O(log d) with fixed degrees of freedom, so true-edge power tends to one. Conditional null independence also permits ordinary BH per layer/method in the simulation. This does not certify shared membership against nonzero private alternatives, and does not imply one global FDR bound across repeated stages or multiple methods.

At fixed depth, independent stage observations and consistent subspace estimates permit induction with the same argument. No information is created: pooling and learned projections make weak relationships accessible to a restricted estimator. The guarantee is for subspace discovery and zero-edge testing, not a general neural optimisation theorem.

## Recovered experiment

Original files: [Python implementation](experiments/ungrouped_abstraction/ungrouped_abstraction.py) and [300 per-method-stage records](experiments/ungrouped_abstraction/ungrouped_abstraction.tsv). Recovered from the original conversation's Library and committed as separate source and result records. Numerical aggregates below recomputed directly from the saved TSV, not a new execution. Reproduce from that directory with:

    python ungrouped_abstraction.py --seed 4200 --reps 20 --out reproduced.tsv

Dependencies: NumPy, SciPy; Python standard library. d=128, 1200 candidates per stage, three stages, initial parent span known, child ranks 3/4/2 withheld from the estimator. Parent coefficients are random unit vectors in the true parent span, shared child assignments uniformly random, labels drawn independently with probabilities .70 shared/.10 private/.20 null. Private child directions are random normalized projections orthogonal to the true shared span. Signal noncentralities are randomly permuted 60*(1+i/120)^(-.65), nulls zero. Only projected Gaussian matrices are explicitly simulated; the full-matrix energy baseline is sampled from its exact marginal noncentral chi-square law using separate RNG, not matched matrix noise. Separate discovery and confirmation noise. Estimate rank using squared Gaussian noise norm bound with tail .01 per stage; not a rank guarantee in the presence of nonzero private signals. BH nominal .05 on each method-stage's confirmation p-values. True zero nulls only count toward FDP. Private recall measures detection of nonzero private edges, not successful identification of the private directions.

Mean results over 20 seeds per stage (fractions):

| Stage | Span alignment | Parent-only shared recall | Learned both | Oracle child | Parent-only weakest quartile | Learned weakest quartile | Learned private recall | Learned null FDP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|.969894|.014262|.812286|.827453|.003288|.630308|.031721|.009844|
|2|.953256|.010065|.733774|.760241|.003068|.523225|.028294|.010334|
|3|.979065|.003258|.809727|.819065|.000711|.632242|.038684|.011366|

Rank correct in 60/60 stages. Span alignment is ||V^T Vhat||_F^2/k. Mean shared recall .785262, weakest quartile .595259, private recall .032900. Complementary subspace private recall .004063/.006270/.000818. The simulation has a power-law-like noncentrality distribution, not a demonstrated population feature importance law. The asymptotic proof is not a finite-sample guarantee for this mixed model.

## Interpretation and open questions

This is positive evidence for reuse of learned abstractions to detect weak shared relationships, and negative evidence for discovering orthogonal private mechanisms using the same representation. Independent confirmation protects against pure null detections but does not establish individual primitive identities, accurate assignment to a shared primitive, or generalization on a raw-input prediction task. A shared span can be computed jointly, and strong joint factorization, multitask and multi-view methods are needed as comparators. The experiment supplies stage order, a known initial subspace, and a restricted rank-one signal family. No clean-checkout rerun or Lean formalization is claimed in this commit.

Next: quantify sensitivity to departures from the shared span; compare with joint low-rank plus residual estimators and evaluate whether retaining supported residual evidence improves detection of genuinely distinct mechanisms. Distinguish discovery of a low-dimensional subspace from recovery of individual regulatory or computational rules. Keep a separate record of false and missed particulars; do not treat absence of significance as absence of a mechanism.
