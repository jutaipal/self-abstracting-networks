# R018 · Can a learned common response expose hidden conditional effects?

21 December 2026. Parent R017 at 6fa5914. Synthetic pilot only. [Request](https://github.com/jutaipal/self-abstracting-networks/blob/1ef5fa0/prompts/2026-12-21-r018/prompts.json).

## Three operations

Use n observations of k outputs. G spans the general predictor, X contains d possible refinements (including products). Assume full column rank, independent rows and unit Gaussian noise in each output. All fitting uses discovery rows only. Define

$$
A=(G^TG)^{-1}G^TX,\quad H=X-GA,\quad
Q=H L^{-T},\quad LL^T=H^TH.
$$

Then $G^TQ=0$, $Q^TQ=I$. Fit $Y_0=G G^+Y$ and keep $Q^T(Y-Y_0)$. This first residual matrix and triangular transform preserve the entire fitted span. Predict on new rows with the frozen A and L. Whitening is sample-specific, and rotations can mix the identities of mechanisms.

For named mechanisms use the dual matrix

$$
V=L^{-T}L^{-1},\quad D=\mathrm{diag}(\sqrt{V_{jj}}),\quad
U=HV D^{-1},\quad Z=U^T(Y-Y_0).
$$

$U^TH=D^{-1}$ and each U column has norm one. Each row of Z tests one feature after every other feature, equivalently its own residual regression. This avoids storing d separate n by n matrices. U itself generally cannot be orthogonal, since $U^TU=D^{-1}VD^{-1}$. Under the model, $Z_j$ has mean $B_j/D_{jj}$ and covariance I. Cross-feature dependence remains. No claim of independence from whitening alone.

Finally split each feature's response across contexts. Learn a direction $u_j$ from the other discovery rows of Z. Starting with equal weights on those rows, let $C_j=I+\sum_{i\ne j} w_{ji} z_i z_i^T$, $u_j=\mathrm{normalize}(C_j^{32}\mathbf1)$, $P_j=u_ju_j^T$. The third operation produces a general profile $m_j=P_j z_j$ and a private residual $r_j=(I-P_j) z_j$ (column notation). They are orthogonal and sum to the original. The rank-one projector merges many context effects into one amplitude. The residual retains contrasts, so any context can specialise. Orthogonality here is across outputs within a feature. Named feature contributions need not be orthogonal across samples.

For a block of dimension h and energy e use a spike plus isotropic Gaussian slab as a smooth evidence rule

$$
p(e,h,t,\pi)=\mathrm{sigmoid}\left[\log\frac{\pi}{1-\pi}+
\frac{1}{2}\left(\frac{te}{1+t}-h\log(1+t)\right)\right].
$$

The normal likelihood ratio gives this expression for a fixed basis, with slab variance t in score units. Use $(t,\pi)=(16,.16)$ for the common coordinate and $(4,.08)$ for private contrasts. Recompute $w_{ji}=.01+p_{shared}(z_i;P_j)[1-p_{private}(z_i;P_j)]$ for other rows. Compare the initial pass to three subsequent revisions. The update is a heuristic, since the estimated basis and weights reuse dependent discovery evidence. Estimate each B row as $D_{jj}$ times the sum of blocks multiplied by their respective $p t/(1+t)$. Preserve unattenuated Z throughout. Reversal means exact reconstruction from the stored split and reopening from that state, not inverting the final prediction. No hard routing or discrete selection inside the model. SPD powers, triangular solves, positive normalisations and sigmoid gates are smooth on the full-rank domain. A rank drop or an exactly orthogonal start is a limitation. Use derivative and reconstruction checks.

## Why sensitivity might improve

With a frozen unit direction at angle a to a true effect of length b in score units, the signed projection has mean $b\cos a$ and unit variance. Its squared statistic has one degree of freedom versus k for the full energy, with noncentralities $b^2\cos^2 a$ and $b^2$. Near alignment this can recover weak signal lost to k-dimensional noise. With orthogonal truth the projected test is powerless. For a discovery direction v, independent directional confirmation at cutoff c has exact conditional power $\Phi(v^TB_j/D_{jj}^{confirm}-c)$ for unit v. No extra information is created by rotating coordinates. The hypothesis is that reliable shared directions are learned better after removing private contamination. Equal performance to a one-pass split would argue against recursion.

## Locked pilot

* 16 paired seeds 18000–18015, discovery and confirmation each 512, independent test 2048. One general covariate plus intercept, 12 contexts, 64 candidate features including 8 rare (~4%) and 24 interactions. Correlated inputs, fresh rows, known unit noise. Six strong shared (5.5), four weak (2.8, two rare and two interactions), two private (7.5), two mixed (5 shared plus 6 private). Amplitudes are population coefficients multiplied by sqrt(512), before partialling. Random signs and random common axis. No truth or group assignments passed into fits.
* Matched alternatives with independent random directions and with dominant private interference along a competing axis. Pure null and independent whole-response row permutation within each split. Preserve output dependence and input correlations. Continuous covariates allow exact row overlap checks. No Sahu samples. This is discovery from a supplied dictionary, not discovery of the dictionary.
* Compare unmerged feature-first conditional OLS, discovery-fold tuned ridge and multi-task group lasso (convex joint optimisation), ordinary independent row spike/slab shrinkage, rank-one reduced-rank regression, one-pass evidence split, revised split and merge-only ablation. Same nuisance treatment and features. Top 12 by predicted effect norm in conditional score units. Confirm in frozen predicted direction with one-sided Bonferroni .05/12, skip zero predictions. The shortlist and significance decisions are evaluation only. Under any null feature the independent Gaussian test controls family error by the union bound even for correlated scores.
* Primary paired outcomes are number of confirmed weak mechanisms of four and independent noiseless excess MSE per output. Also record all true and false calls, rare and interaction recovery, private and mixed recovery, costs and null family error. Compare specifically to one pass and conventional controls. No superiority claim on pilot seeds. If warranted, freeze a separate seed range and sample-size sweep with checkpoints. Report losses and failed controls, even if prediction improves. No large compute commitment.
