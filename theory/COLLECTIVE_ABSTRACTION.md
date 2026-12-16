# Collective abstraction without a strong individual anchor

## Scope

This is an analytical Gaussian sequence-model theorem, extending RECURSIVE_DISCOVERY.md. It removes decreasing ambient dimension and the need for a strong single anchor observation. It does **not** remove supplied group membership, layer order, or the known candidate connections. A joint learner with the same shared observations can exploit them; the lower bound is for group-local tests with no external upstream information. No claim of a novel spectral estimator or a general theorem against holistic neural training.

## 1. Group-local detection obstruction

For j=1,...,K, observe Y_j=sqrt(lambda) u_j v^T+Z_j, all d x d. Under the alternative the u_j and shared v are independent uniform Rademacher vectors divided by sqrt(d); each Z_j has independent standard normal entries, independently across matrices. Null: all means zero. Let P be null and Q the mixture alternative.

For an independent copy of the latent variables write A_j=u_j^T u'_j and B=v^T v'. The likelihood ratio second moment is E_P[(dQ/dP)^2]=E exp(lambda B sum_j A_j). Condition on B, use E exp(t A_j)=cosh(t/d)^d<=exp(t²/(2d)), and independence over j. This bounds the second moment by E exp(K lambda² B²/(2d)). Introducing a standard normal H via exp(x²/2)=E exp(Hx), and applying the same sub-Gaussian bound to B, gives

E_P[(dQ/dP)^2] <= E exp(K lambda² H²/(2d²))
                 = (1-K lambda²/d²)^(-1/2),

when delta=K lambda²/d²<1. Hence TV(P,Q)<=0.5 sqrt((1-delta)^(-1/2)-1). For any group-local test of size alpha its average power under this prior is at most alpha+TV. This bounds average and worst-case power, not each fixed direction. If the learner sees r independent replicates of each matrix with the same latent means, the standardized average is sufficient for presence testing, with lambda replaced by r lambda. Thus two splits replace delta by 4 delta, without changing an asymptotic vanishing-delta regime. This lower bound includes group-local pooled tests and unlimited computation. It does not bound tests also using other groups which reveal the u_j.

## 2. An abstraction emerges from individually weak matrices

For the first layer, group K0 independent matrices sharing u on the left, each with a distinct unknown right v_j. All d x d, lambda=o(d), so every individual matrix is undetectable at high average power at small size, by the K=1 bound. Form C=sum_j Y_j Y_j^T-K0*d I. Its signal is K0*lambda uu^T. Expand C as signal plus cross terms sqrt(lambda)(u h^T+h u^T), h=sum_j Z_j v_j, plus W=ZZ^T-K0*d I, where Z concatenates the independent Gaussian matrices.

Conditional on the latent directions h~N(0,K0 I_d). For the spectral norm, ||cross||<=2 sqrt(lambda)||h||=O_P(sqrt(K0 lambda d)). Also ||W||=O_P(d sqrt(K0)+d). For completeness, for a fixed unit x, x^T ZZ^T x~chi²_(K0*d). Its usual exponential tail bound is P(|x^T W x|>2 sqrt(K0*d*t)+2t)<=2e^(-t) (from the Gaussian MGF). Apply to a 1/4 net of the unit sphere of size <=9^d, with t=4d, and ||W||<=2 max_net|x^T W x|. The latter follows by approximating a maximizing unit vector and bounding the two difference terms by 2*(1/4)||W||. Thus the bounds hold with failure probability exponentially small in d; the h norm has the same type of chi-square bound. Constants do not depend on the planted directions.

Let uhat be a top eigenvector of C. Variational optimality gives K0 lambda (1-|u^T uhat|²)<=2||C-K0 lambda uu^T||. Therefore alignment tends to one if

K0 lambda²/d² -> infinity, K0 lambda/d -> infinity.

This pooling is ordinary spectral estimation; the result uses many distinct weak relationships, not a single individually strong feature. A group of many matrices *is* collectively strong and supplied as a candidate group. If many groups are screened for a root, use independent confirmation; the construction below assumes supplied true root groups, not blind clustering. Their constituent right directions need not be estimated.

## 3. Later groups are invisible even to pooled tests, but guided recovery works

For the child group in Section 1 assume the upstream unit estimates uhat_j were learned from data independent of the current matrices conditional on all latent directions, and every squared cosine a_j>=eta>0. Project q_j=Y_j^T uhat_j = sqrt(lambda) r_j v+g_j, r_j=u_j^T uhat_j. Conditional on upstream estimates and truth, the g_j are independent N(0,I_d). If signs of r_j were known, the sum of sign(r_j) q_j has mean sqrt(lambda) sum |r_j| v and covariance K I. Its normalized direction has alignment tending to one if K lambda/d -> infinity.

Signs need not be given: choose q_1 as reference and multiply q_j by sign(q_1^T q_j) (use sign=1 at zero). This aligns to a common orientation, with probability tending to one provided lambda²/d dominates log K and lambda=o(d). To prove this, orient q_1 for the argument by sign(r_1). With exponentially high probability v^T sign(r_1) q_1 >= sqrt(lambda eta)/2 and ||q_1||<=C sqrt(d), by Gaussian and chi-square tails. Conditional on q_1, every sign(r_1 r_j) q_1^T q_j for j>1 is normal with mean >=lambda eta/2 and variance ||q_1||², hence error <=exp(-c_eta lambda²/d). Union bound over K and reference failure. On this event the signed sum equals sign(r_1) times the oracle-sign sum. Do not condition the Gaussian sum on the sign event as if it were still Gaussian; bound the oracle Gaussian and the sign failure separately. The oracle noise norm is O_P(sqrt(Kd)), and the ratio to parallel mean is O_P(sqrt(d/(K lambda))). For polynomially many groups the same bounds hold simultaneously using union bounds and exponential Gaussian concentration.

We have both a collective information-theoretic obstruction and a recovery condition. For sqrt(d)<<lambda<<d, there is a nonempty range

d/lambda << K << d²/lambda².

The left inequality ensures consistent estimation of the new child after the upstream abstractions are known. The right ensures that no group-local presence test using just those matrices (even pooled) has high average power at small size. This is not an impossibility theorem for joint inference given the upstream data.

## 4. Explicit equal-dimensional hierarchy

Fix depth L. Take integer D->infinity, and set

d=D^8, lambda=D^6, K=D^3, K0=D^6.

For the root layer take K independent latent primitives. Each is observed in K0 independent weak rank-one matrices sharing it with distinct independent nuisance directions. Root candidate groups are supplied. By Section 2, K0 lambda²/d²=D² and K0 lambda/d=D⁴; each root is consistently recovered up to sign. The concentration bounds and polynomial number K give simultaneous recovery. No single matrix has nonvanishing isolated detection advantage because lambda²/d²=D^-4.

Each subsequent layer contains K independent new latent primitives. For each child, one matrix connects it to each of the K previous-layer parents, with independent Gaussian noise. All groups, layers and parent indices are supplied. Each child has its own set of K matrices (distinct edge observations); the parent directions are shared across children. Give all procedures the same observations, with two independent splits per edge if confirmation is used.

Here K lambda²/d²=1/D ->0, even with two splits (4/D). Every child group is invisible to its own group-local presence test under the stated prior, no matter how it jointly processes its K matrices. However K lambda/d=D -> infinity, and lambda²/d=D⁴, so Section 3 gives simultaneous high-quality recovery of every new child direction from the preceding layer. Induct over fixed L, with a uniform alignment lower bound eta=1/2. Root errors and all finite-depth layer errors tend to zero uniformly by the stated Gaussian tail bounds and polynomial union bounds. Each learned child is reused as an abstraction in the next layer. The hierarchy has equal dimension at every level; no individually strong seed exists.

For local tests at size alpha_D=1/D (or smaller), the expected fraction of detected child groups at any layer tends to zero by linearity of expectation and the mixture power bound, regardless of dependencies between tests. Markov implies the fraction tends to zero in probability. Since K grows, we do NOT claim the probability of any discovery tends to zero. The recursive learner recovers all child directions simultaneously with probability tending to one. The local comparator may pool the root groups too; its restriction is the lack of using the root/other-layer evidence for child-group decisions. All-data joint likelihood or alternating factorization is an important stronger comparator and is not ruled out.

### Confirmation and particulars

After fixing all estimates from discovery, confirm each edge using T_ij=uhat_i^T Y_confirm,ij vhat_j. Under a truly zero matrix, conditional on discovery, this is standard normal. Use threshold sqrt(2 log(2N/alpha)) where N is the total candidate edges, polynomial in D, to control any false acceptance of a zero matrix by alpha. Under every true edge in the construction, |mean|=(1-o_P(1))*sqrt(lambda), uniformly, so all pass with high probability for alpha=1/D. This confirms nonzero projected signal, NOT shared-primitive identity against a nonzero private alternative. The latter needs a separately calibrated comparison and independently supported residuals. Do not prune an unconfirmed private direction as if absent; retain unresolved evidence. Root groups are known true in this theorem and nuisance directions are not claimed recovered; the same root data may not be counted twice for confirmation.

### Prediction and graph escape

In the separate disjoint-context whitened bilinear prediction model of RECURSIVE_DISCOVERY.md, optimal scalar refitting on the recovered directions leaves weighted relative omitted-mechanism risk at most 1-eta² whenever all squared alignments >=eta. Since the minimum alignment tends to one in probability, the fraction of omitted-mechanism risk remaining tends to zero, for any nonnegative importance weights with positive sum (including power-law weights). This concerns the later edges, not the root nuisance directions, and oracle population refitting, not finite-sample weights. It does not identify the Gaussian observations with sufficient statistics of a raw-input neural model. If a better decoded predictor is independently supported, Reconstruction.lean gives a function-space path from the old graph by temporarily computing both, followed by contraction.

## 5. Prior art and research direction

The likelihood-ratio method, spectral concentration, multi-view subspace estimation and coherent pooling are established techniques. See e.g. [Detection limits in spiked matrix models (2018)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2018/EECS-2018-31.html) and [a spectral method for multi-view subspace learning](https://arxiv.org/abs/2410.19125). This is a constructive mathematical instance of recursive discovery, not a priority claim. It shows a genuine separation between group-local detection and cross-layer reuse of learned abstractions. Root groups need many more relationships than subsequent groups. The potential research contribution is a statistically calibrated algorithm that learns the grouping and topology, not merely this supplied hierarchy.

Remaining questions: infer shared groups (including private directions and unknown rank), test nonzero private versus shared alternatives without evidence reuse, handle arbitrary signs and composition beyond rank one, derive finite-size budgets, and compare with all-data spectral/ALS/message passing at matched memory and compute. No experiment or full probability formalization in this commit.

## 6. Lean scope

Collective.lean contains the variational alignment inequality from a uniform spectral error bound, the explicit exponent identities for the separation window and root pooling, and a confirmation good-event inequality. Gaussian mixture, net concentration, asymptotic sign alignment and hierarchy recovery are analytical, not Lean-verified. Build status must be checked before claiming machine verification. The previous Discovery.lean compile error was corrected at 47220de (strict positivity converted to nonnegativity).

## 7. Unequal strengths and the long tail

The same likelihood-ratio calculation for known heterogeneous noncentralities lambda_j>=0 gives a group-local bound with delta=sum_j lambda_j²/d² (replace by sum_j (r_j lambda_j)²/d² for r_j replicate matrices per edge). The reuse of r_j here means replicate count only; use b_j below for signed direction alignment. Condition on the shared overlap B and bound each independent upstream overlap using its own lambda_j, then sum the sub-Gaussian variance parameters. This is not a bound if upstream directions have nontrivial dependence under the prior.

With independently recovered parents, q_j=sqrt(lambda_j) b_j v+g_j, known signed cosines b_j. For a linear combination q=sum_j w_j q_j, its signal noncentrality is (sum_j w_j sqrt(lambda_j) b_j)²/sum_j w_j², maximized by w_j proportional to sqrt(lambda_j) b_j by Cauchy-Schwarz. The optimum equals sum_j lambda_j b_j². This is the independent-query case of the earlier GLS innovation identity; correlated queries require covariance weighting, not a naive sum. If all b_j²>=eta, the effective guided noncentrality is at least eta sum_j lambda_j. Consistent direction recovery follows when eta sum_j lambda_j/d -> infinity. With unknown signs and magnitudes this is an oracle benchmark: the feasible sign alignment in Section 3 needs adequate cross-query SNR, and discarding unalignable queries can reduce the sum. With unequal lambda_j, a sufficient sign condition for the retained group is min_j(lambda_ref lambda_j/d)>>log K with lambda_ref, max lambda_j=o(d), plus a uniform positive squared parent alignment. Weighted pooling with w_j=sqrt(lambda_j) times the estimated sign still attains noncentrality at least eta sum_j lambda_j when signs are correct (no knowledge of b_j magnitude required). The corresponding noise norm is O_P(sqrt(d sum_j lambda_j)).

Thus a succinct general sufficient window is

sum_j lambda_j² << d² << (sum_j lambda_j)²,

with positive alignment and sign recovery. Equivalently, define effective number K_eff=(sum lambda_j)²/sum lambda_j² for a nonzero group. Guided recovery can be strong while unassisted detection is weak when evidence is spread across many distinct, individually weak relationships. This does not require a particular power law and should not be confused with power-law population importance (lambda is noncentrality, determined jointly by sample information, amplitude and noise). For a pure noncentrality power law lambda_j=A j^(-p) at K growing, the effective number scales as K for 0<=p<1/2, K/log K for p=1/2, K^(2-2p) for 1/2<p<1, (log K)^2 for p=1, and stays bounded for p>1 (constants depend on p). These follow from integral comparison of sums j^(-p) and j^(-2p). A steep tail does not by itself guarantee an abstraction-induced separation: a dominant head can exhaust the squared information while the usable tail carries too little summed information. A selected tail band may behave differently. Sign learning, unknown shared membership and true private residuals must be considered separately. This provides a more explicit theoretical explanation for why the project should study the distribution of *statistical support*, not only population importance.
