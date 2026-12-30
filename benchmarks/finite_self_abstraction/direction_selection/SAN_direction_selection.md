# Direction selection under a finite exploration budget

30 December 2026 · Independent SAN analysis · No repository changes

**Recommendation.** Correct the estimated strength for accidental fit. Use directional noise estimates or independent repeat measurements when correcting orientation. Preserve competing directions until their value for the decision has been compared. Spend cheap probes more freely than admitting a rule to the predictor.

## 1. The finite null

Let $Y$ contain the residuals on $K$ predeclared, comparably scaled objectives. Work in the $d=n-1$ dimensional centred row space, or its remaining orthogonal complement after projecting out predeclared nuisance terms. Projection indices below are in those coordinates. Fit a fixed rank-$r$ family of candidate columns with orthogonal projector $P$. Collinear copies do not add rank. For one residual $y$ the best squared alignment with a linear combination of the columns is

$$
q=\frac{y^\top P y}{y^\top y}.
$$

With the residual direction uniform on the sphere independently of the fixed span, rotate the first $r$ axes onto the span. A standard normal vector divided by its length has that uniform direction. The squared lengths in the two blocks before normalisation are independent chi-squares with $r$ and $d-r$ degrees of freedom. Therefore for $0<r<d$,

$$
q\sim\mathrm{Beta}(r/2,(d-r)/2),\qquad
E_0q=r/d,\qquad \mathrm{Var}_0 q=2r(d-r)/(d^2(d+2)).
$$

For $r=0$ the fit is zero. For $r=d$ the fit is one for every nonzero response, including noise. The signed score $(q-r/d)/(1-r/d)$ for $r<d$ is the familiar adjusted coefficient of determination. It removes this null mean. It is not an unbiased estimate of the best future squared correlation. Keep negative estimates in the log. Clipping before comparing many candidates recreates a positive noise baseline.

With 64 centred rows and 80 independent Gaussian columns, $r=d=63$. The old perfect fit contains no ranking information. A prior, a constraint on the class of combinations, or independent observations can still select a useful direction. For a frozen single vector on fresh isotropic noise, expected squared correlation is $1/(n_{\rm fresh}-1)$, regardless of the original search width. In particular $1/1023=0.000978$.

### Boundaries

* The beta law is for one fixed span and one response. The mean also follows from an isotropic second moment of the normalised response. Exchangeability alone need not give the beta law.
* For a fixed linear smoother $H$, the mean fitted energy fraction on isotropic noise is $\mathrm{tr}(H^\top H)/d$. This is generally different from squared correlation of $Hy$ with $y$. Avoid mechanically substituting an effective rank into the beta law.
* After selecting the best of $m$ independent identically distributed null scores with CDF $F$, the maximum has CDF $F^m$. Shared variables and adaptive selection invalidate that product in general. Refit the whole search on shuffled data within a valid exchangeability design, including feature generation, rank choice and direction learning. Keep correlated blocks together, respect time order and avoid exchanging incompatible groups. For correlated rows, first whiten with a justified covariance model or use matched block controls. Do not divide by the nominal row count when rows share information.
* A frozen random proposal cannot establish its own utility. Use independent group splits for discovery, reassessment and final reporting. Only the final report needs a locked test.

## 2. A direction can change when the correction has geometry

Radial subtraction $v'=(1-\tau/\|v\|)_+v$ preserves the ray whenever nonzero. Subtracting a scalar multiple of identity from an evidence matrix preserves its eigenspaces. Coordinate soft thresholding can turn the vector but depends on an assumed sparse basis. The SAN hypersphere guard itself cautions against unvalidated shrinkage of correlated regression weights.

For the multi-output case define

$$
A=Y^\top P Y,\quad B=Y^\top Y,\qquad
\widehat G=A-\frac{r}{d-r}(B-A)=\frac{A-(r/d)B}{1-r/d}.
$$

Suppose $Y=M+E$, with $P$ fixed independently of the estimation errors, $E$ mean-zero, uncorrelated across the $d$ row coordinates, and with common within-row covariance $C$ across the $K$ objectives. Noise correlations within each row are allowed. Conditional on $M,P$,

$$
E[A]=M^\top PM+rC,\qquad
E[B-A]=M^\top(I-P)M+(d-r)C.
$$

If $PM=M$, this gives $E[\widehat G]=M^\top M$. Otherwise it subtracts real signal outside the family as well, by $rM^\top(I-P)M/(d-r)$. This matters in discovery. Prefer a separate estimate of $C$ when residual signal is plausible. The true noise estimate can be perturbed to assess how often the proposed direction changes. At $r=d$ the internal noise estimate does not exist.

The leading eigenspace of $\widehat G$ is a candidate for reproducible residual energy in the chosen metric. If noise is anisotropic this can rotate the direction. Example for $r/d=1/2$,

$$
A=\begin{pmatrix}4&0\\0&3\end{pmatrix},\quad
B=\begin{pmatrix}7&1\\1&4\end{pmatrix},\quad
2A-B=\begin{pmatrix}1&-1\\-1&2\end{pmatrix}.
$$

The leading direction changes from $(1,0)$ to approximately $(-0.526,0.851)$, up to sign. If one maximises the relative ratio $u^\top A u/(u^\top B u)$, the correction is monotone in this ratio and cannot change its maximiser. The chosen objective matters.

For two noisy **independent** estimates $L_1,L_2$ of the same loading matrix $L$ in an aligned coordinate system, with mean $L$, use

$$
\widehat G_{\rm repeat}=\tfrac12(L_1^\top L_2+L_2^\top L_1),\qquad E\widehat G_{\rm repeat}=L^\top L .
$$

This works even with no spare residual degrees of freedom if the estimates actually meet the assumptions. Overlapping training folds, shared nuisance effects and unidentified signs or rotations can violate them. Align to a common reference independent of the evaluation noise. For ridge fits the estimand can be the regularised map, with shrinkage bias relative to the physical map. Use held-out prediction to check it. A negative eigenvalue is possible. Do not feed this indefinite matrix into the Bayesian covariance update. Its use here is to generate candidates. A selected largest eigenvalue can be optimistic even with entrywise unbiased estimation. When repeated fits disagree on individual axes but agree on the subspace, retain the subspace using averages of projectors and evaluate directions inside it.

## 3. What to buy when unsure

Take a finite set of possible worlds $h$ with weights $\pi_h$ from previous independent tasks, group resampling or explicit sensitivity scenarios. State which interpretation applies. Each world supplies a loss, a finite set of affordable continuations, and a gain $G_h(S)$ for a portfolio $S$ of probes including any follow-up decisions. Include stopping. With common probe costs $c(S)$ and budget $b$, define the reference $G_h^*=\max_{c(S)\le b} G_h(S)$. One proposed criterion is

$$
\arg\min_{c(S)\le b}\ \sum_h \pi_h
\left[R_h(S)+\lambda_h (R_h(S)-\epsilon_h)_+\right]+\eta c(S),
\qquad R_h(S)=G_h^*-G_h(S).
$$

Set a high $\lambda_h$ when foregoing a recoverable discovery in that world is particularly costly. $\epsilon_h$ is the tolerable loss. Price the cost of a wasted probe once. Use $\eta=0$ if the hard cap is the only cost concern. Identify successes by mechanism when useful, because mean accuracy can hide them. Hard safety and catastrophic-loss constraints remain separate. The parameters are preferences, not data-derived facts. Where weights are uncertain, test how the policy changes over a plausible range. This is an expected regret rule with an extra penalty for large misses. There is no significance threshold.

Example of breadth. One of three alternative routes is fruitful, with mutually exclusive world probabilities 0.60, 0.25 and 0.15. Testing a route perfectly reveals whether it works. A covered route returns one unit. At a cost of 0.30 per trial and a two-trial parallel cap, the second route is not worth 0.30 on expected reward alone. With zero tolerance and a doubled penalty for missing that second route, its expected avoided loss is 0.50. Test both. Two copies of the first test cannot cover the second route. Adaptively, stop early if the first succeeds. Uncertainty should broaden the search when the extra choices cover meaningful, different possibilities.

### Linear observation model

Let the uncertain state have covariance $\Sigma_h$, measurements $V_{h,S}x+\xi$ and noise covariance $N_{h,S}$ independent of $x$. For a linear goal $T_hx$ and squared error under a Gaussian model, or optimal linear prediction with known second moments,

$$
D_h(S)=\Sigma_h V_{h,S}^\top(V_{h,S}\Sigma_h V_{h,S}^\top+N_{h,S})^{-1}V_{h,S}\Sigma_h,\qquad
G_h(S)=\mathrm{tr}(T_hD_h(S)T_h^\top).
$$

With a scalar target vector $t$ and common $D$, average gains are $\mathrm{tr}(W D)$ with $W=E[tt^\top]$. This preserves uncertainty, including opposite directions that would cancel under averaging vectors. Use a separate scenario loss for signed utilities where opposites do not represent equivalent choices. Exact duplicates with shared noise do not create information. Use the supported subspace for singular systems. An independent repeat may be valuable. A component at an oblique angle can reduce more target error than a perfectly orthogonal direction.

**Worked pair.** Let $x,y$ be independent with unit variance and the goal be $x$. At equal costs one can measure $x+y$ or $x-y$ each with independent noise variance 1/4, or $x$ directly with noise variance 1. A single direct probe removes 0.500 of goal variance versus 0.444 for either mixture. With two probes the best direct-plus-mixture choice removes 0.643. The two mixtures together remove 0.889. In a different example, two fair signs determine their product but each separately predicts nothing. A linear covariance criterion alone cannot discover that pair. Include nonlinear continuations and score them as bundles.

For discrete decisions outside linear models, use the drop in optimal expected downstream loss after observing the probe outcomes and choosing the best remaining continuation. At equal remaining action sets this is
$\min_a E[L(a,h)]-E_z[\min_a E[L(a,h)\mid z,S]]$.
When a probe changes remaining resources or enables new models, explicitly include those changes in the second minimisation. For small catalogues enumerate singles and bundles. At larger sizes use a bounded shortlist with diverse alternatives and limited backtracking. Keep a random audit sample of low-ranked proposals to estimate missed opportunities.

## 4. Where the visionary vector enters

There are distinct implementations.

* The [stage 12 calculation](https://github.com/jutaipal/self-abstracting-networks/blob/11c224a/visionary_creativity/run_stage12_sellout_and_visionary_vector.py#L466-L473) takes the negative log-density gradient and projects away the first two prior principal components before normalising. In a standardised, feasible search space this is $v=\mathrm{unit}[(I-U_2 U_2^\top)(-\nabla\log\rho(z))]$. Use a fallback when that residual is nearly zero. Its strength and reliability are unknown until checked.
* [SAN's field](https://github.com/jutaipal/self-abstracting-networks/blob/dce7844/san/visionary/field.py#L260-L308) estimates the local density pull by a kernel average and includes a low-shift fallback. [Its soft projection](https://github.com/jutaipal/self-abstracting-networks/blob/dce7844/san/visionary/field.py#L372-L419) limits cosine with the pull in the ordinary non-collinear case. [The solver](https://github.com/jutaipal/self-abstracting-networks/blob/dce7844/san/visionary/solver.py#L468-L515) uses supplied or outward cues and multiple sparse proposals. The full solver is not tested here.
* [Stage 24A](https://github.com/jutaipal/self-abstracting-networks/blob/11c224a/visionary_creativity/run_stage24a_hasa_horizon_director.py#L278-L292) combines two normalised local gradients. SAN's [tradeoff function](https://github.com/jutaipal/self-abstracting-networks/blob/c463d67/san/hasa/experimental_direction.py#L538-L615) normalises the minimum-norm point on their line segment, when nonzero. For unit inputs that is the bisector. It is a local first-order direction, not a certificate for a finite jump.

**Proposed use.** Incorporate a visionary direction as a competing scenario. If the density field and task directions live in different spaces, first map the proposal through an estimated or measured change in task outcomes. For an axial quadratic goal in the same space, mix $W_0$ of unit trace with $vv^\top$,

$$
W_\alpha=(1-\alpha)W_0+\alpha vv^\top .
$$

This is a prior choice, not a new observation. A novelty prior must earn its weight from completed independent tasks. Use paired comparisons against a policy that ignores it and a random direction off the familiar subspace. With few independent tasks, regard $\alpha$ as a sensitivity parameter and retain a small exploratory allocation. If a large loss from missing a rare mechanism matters, also evaluate scenario regret rather than using only the average. The scenario regret policy in section 3 is a proposal. The following probe experiment tests mean gain only.

## 5. Independent numerical checks

All numbers below are synthetic and exploratory. No empirical result here establishes future real-world benefit.

### Earlier and later SAN revisions

The [old projection code](https://github.com/jutaipal/self-abstracting-networks/blob/dce7844/san/hasa/experimental_direction.py#L151-L204) and [earlier audit](https://github.com/jutaipal/self-abstracting-networks/blob/8e3c09d/benchmarks/finite_self_abstraction/direction_review/README.md) concern in-sample subspace fitting. At 80 columns, 64 samples, 40 seeds, I reproduced squared correlation 1.000 on fitting and 0.000919 on 1,024 new observations. The [later ridge and held-out-fold implementation](https://github.com/jutaipal/self-abstracting-networks/blob/c463d67/san/hasa/experimental_direction.py#L312-L452) gave 0.7290 in-sample, 0.0248 across held-out folds and 0.000924 on fresh data. The concatenated held-out-fold scores share training observations and are not independent. These are squared correlations and not predictive R².

In that revision the [goal-oriented update](https://github.com/jutaipal/self-abstracting-networks/blob/c463d67/san/hasa/experimental_direction.py#L921-L963) already has the correct real-Gaussian factor of one half and a target variance criterion. Preserve both. The nominal permutation calculation keeps the fold predictions fixed after fitting them to other labels, so its calibration for the complete adaptive learner is not guaranteed. Concatenating permuted groups can break alignment for unequal or interleaved groups. Use valid group-level resampling and rerun the actual adaptive pipeline if calibration is needed.

### Direction estimation

In 500 paired simulations with six residual axes and independent errors in centred row space, the signal vector lies inside a fixed subspace. Noise SD was 0.7 on every axis or 2 on one irrelevant axis and 0.3 elsewhere. The result is mean squared cosine to the known signal, where 1 is perfect axial agreement.

| Noise | Rank of 63 | Raw | Corrected from residuals | Known noise covariance |
|---|---:|---:|---:|---:|
| Equal | 8 | .959 | .959 | .959 |
| Equal | 32 | .950 | .940 | .950 |
| Equal | 62 | .939 | .848 | .939 |
| Unequal | 8 | .850 | .936 | .937 |
| Unequal | 32 | .073 | .870 | .903 |
| Unequal | 62 | .009 | .348 | .862 |

The rank-62 estimate has one remaining noise degree of freedom. Its leading eigenvalue was badly inflated on average even with the correct matrix expectation. In a separate repeated-measurement test on 32 rows, unequal noise SDs 1.6 and 0.3, the raw, scalar-subtracted and independent cross-product estimates scored .019, .019 and .931. With equal SD 0.65, all scored .958 to rounding. The [existing guard](https://github.com/jutaipal/self-abstracting-networks/blob/dce7844/san/guards/hypersphere.py#L34-L95) was checked for the radial invariant. Use it for amplitude under its stated conditions.

### Ranking and false negatives

One weak source with population correlation 0.22 was hidden among 12 independent single-column Gaussian candidates on 64 rows. The same held-out-fold scores and the same initial screens were available to both methods. There were three follow-up places. In 200 seeds:

* The [single-candidate cutoffs](https://github.com/jutaipal/self-abstracting-networks/blob/c463d67/san/hasa/adaptive_acquisition.py#L332-L361) of permutation p at most .12 and out-of-fold R² at least .015 retained the source among the first three on 57 occasions. On average 0.66 of three places were filled.
* Filling spare places uniformly from the remaining pool gave 90/200. Ranking all candidates by absolute held-out-fold correlation gave 140/200. The paired gain was 25 percentage points. A descriptive paired seed bootstrap gave 17.5 to 33 points (5,000 draws, seed 9967).
* With shuffled outcomes the former signal column entered the shortlists on 28.5% and 26.5% of trials respectively, close to the 25% random inclusion probability. Every proposed discovery in this null would be false. Probing is not acceptance. These are component ablations, not complete controller comparisons.

### Visionary comparison

Each of 400 seeds generated an eight-dimensional effort cloud, a location displaced both along and away from its two common directions, and twelve possible unit measurements, two of them nearly duplicative. Each method had the same number of pilot labels and bought exactly two measurements. All 66 pairs were scored. Noise variance and prior latent-state variance were one. The goal was a scalar functional $t^\top x$ with $\|t\|=1$. The evaluation uses the exact variance reduction for the hidden goal, avoiding Monte Carlo noise from measuring outcomes. It is an offline selection test.

Pilot labels were $Xt+e$ with standard Gaussian inputs and noise. With working prior covariance $I/8$, the pilot estimator used $C=(8I+X^\top X)^{-1}$, $m=CX^\top y$, $W_0=(C+mm^\top)/\mathrm{tr}(C+mm^\top)$ and $\alpha=0.35\,\mathrm{tr}(C)/(\mathrm{tr}(C)+m^\top m)$. These are choices for this test. The true target scenarios are deliberately different from that working prior. The stage 12 form used SAN's kernel field instead of the original mixture density. The soft SAN variant used the pilot direction as cue. The joint variant used the pilot and negative field directions. The random control projected a random vector away from the same two PCs.

| Pilot rows | Goal mechanism | Pilot only | Projected novelty | Random off-axis | Soft SAN cue | Joint |
|---|---|---:|---:|---:|---:|---:|
| 4 | Unfamiliar | .162 | .261 | .160 | .150 | .218 |
| 4 | Familiar | .160 | .123 | .129 | .151 | .181 |
| 4 | Unrelated | .150 | .128 | .136 | .149 | .141 |
| 32 | Unfamiliar | .275 | .283 | .273 | .273 | .279 |
| 32 | Familiar | .259 | .256 | .256 | .259 | .262 |
| 32 | Unrelated | .253 | .253 | .251 | .253 | .253 |

In the unfamiliar and familiar worlds the target is a noisy version of the corresponding displacement used to construct the location. This is intentionally a strong cue. The projected novelty vector has mean absolute cosine .996 with the planted unfamiliar displacement before adding target noise. In the unrelated world the target is independent. The comparison tests the mechanism and a failure mode, not how often novelty works in practice. The full signed task metrics, asymmetric miss weights, multi-step policy and real transfer require independent testing. See vision_summary.csv for paired 95% bootstrap intervals on differences, with 4,000 resamples of whole seeds using seed 992. They describe these fixed toy families only.

## 6. Practical change to SAN

1. Preserve cross-fitting and the goal operator. Keep raw signed exploration scores, held-out gains, rank, uncertainty and the conditions for reopening each path. Avoid p-value eligibility requirements for inexpensive probes. Distinguish unobserved from zero.
2. In a fixed low-rank span, compare the raw and matrix-corrected eigenspaces. For learned or saturated spans use independent replicates, regularised directions and group-disjoint transfer. Allow the raw map to win. Do not assume directions from different folds have the same sign.
3. Give the visionary field its own proposal source. Use paired outcomes on previous independent tasks to calibrate its weight. Include an effort-independent control. Let ordinary, oblique and joint proposals compete as bundles, with costs and consequences of misses recorded.
4. Re-evaluate after actual observations. Keep admission to final prediction independent from the exploratory ranking. Track top-budget recovery, worst missed gain, retained rare mechanisms, effort and false acceptance on matched nulls.

### Related methods

* [Adjusted coefficient of determination, University of Chicago](https://statistics.uchicago.edu/~burbank/stat224/lectures/02chapter_toc.html).
* [Walther et al., 2016, NeuroImage, section on crossvalidation](https://www.diedrichsenlab.org/pubs/Walther_Neuroimage_2016.pdf#page=3) uses independent partitions for unbiased inner products in distance estimation.
* [Attia, Alexanderian and Saibaba, 2018](https://arxiv.org/abs/1802.06517) develops goal-oriented Bayesian experimental design.

The synthesis and proposed SAN changes here are not novelty claims.

