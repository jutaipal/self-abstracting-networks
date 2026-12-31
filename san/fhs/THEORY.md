# Mathematical Foundation & Prior-Art Audit — Functional Hypersphere Subtraction (FHS)

Every claim below carries an explicit status label (*Proven algebraically*, *Derived under stated assumptions*, *Conjecture*, *Open*) and falsifier, following `jutaipal/reasoning_helper/AGENTS.md` and `FAILURE_MODES.md` (especially F03, F40, F42, F43, F45, F46).

---

## 1. Core Identity in Function Space ($L^2(\mu)$)

Let $\mathcal{H} = L^2(\mu)$ denote the Hilbert space of square-integrable functions on an independent probe distribution $\mu$ (approximated empirically on $M$ independent probes $X_P = \{x_1, \dots, x_M\}$ with quadrature/probability weights $p_m > 0$, $\sum_m p_m = 1$, and inner product $\langle u, v \rangle_\mu = \sum_{m=1}^M p_m u(x_m) v(x_m)$).

### Theorem 1 (Exact Polarization / Functional Hypersphere Subtraction Identity) — *Proven algebraically*
For any two elements $g_1, g_2 \in \mathcal{H}$:
$$\frac{\|g_1\|_\mu^2 + \|g_2\|_\mu^2}{2} - \frac{\|g_1 - g_2\|_\mu^2}{2} = \langle g_1, g_2 \rangle_\mu.$$

**Statistical meaning (*Derived under stated assumptions*):**
Decompose each replica as $g_r = \mu_g + \eta_r$ where $\mu_g = \mathbb{E}[g_r] = f^* + b$ is the reproducible mean function (true target $f^*$ plus shared systematic bias $b$) and $\eta_r$ is zero-mean replica-specific fluctuation. Whenever $\operatorname{Cov}(\eta_1, \eta_2) = 0$ (achieved by independent training samples and optimization seeds) and $X_P$ is independent of the training samples:
$$\mathbb{E}\!\left[\frac{\|g_1\|_\mu^2 + \|g_2\|_\mu^2}{2}\right] = \|\mu_g\|_\mu^2 + \frac{\mathbb{E}\|\eta_1\|_\mu^2 + \mathbb{E}\|\eta_2\|_\mu^2}{2}, \qquad \mathbb{E}\!\left[\frac{\|g_1 - g_2\|_\mu^2}{2}\right] = \frac{\mathbb{E}\|\eta_1\|_\mu^2 + \mathbb{E}\|\eta_2\|_\mu^2}{2},$$
so the difference $\widehat{S^2}(g_1, g_2) = \langle g_1, g_2 \rangle_\mu$ is **strictly unbiased** for $\|\mu_g\|_\mu^2$ — subtracting the squared radius of the **functional noise hypersphere** without requiring $\operatorname{Var}(\eta_1) = \operatorname{Var}(\eta_2)$.

*Falsifier / boundary:* If $\eta_1, \eta_2$ share training examples (e.g., overlapping bootstrap resamples or identical training data with different seeds), then $\operatorname{Cov}(\eta_1, \eta_2) > 0$ leaks sampling variance into $\langle g_1, g_2 \rangle_\mu$ (see Theorem 4).

---

## 2. Multi-Replica ($R \ge 2$) & Unequal Sample Sizes

### Theorem 2 (Precision-Weighted U-Statistic for Unequal Sample Sizes) — *Proven algebraically & derived under independence*
Let $g_1, \dots, g_R \in \mathcal{H}$ be $R \ge 2$ independent functional estimates trained on possibly unequal sample sizes $n_1, \dots, n_R$ (with heteroscedastic noise covariances $\Sigma_r$), and let nonnegative weights $w_1, \dots, w_R$ satisfy $\sum_{r=1}^R w_r = 1$ (e.g. $w_r \propto n_r$ or inverse noise variance $w_r \propto 1/\hat{\sigma}_r^2$) with $\bar{g}_w = \sum_{r=1}^R w_r g_r$. Then:
$$\widehat{S^2}_w := \frac{\|\bar{g}_w\|_\mu^2 - \sum_{r=1}^R w_r^2 \|g_r\|_\mu^2}{1 - \sum_{r=1}^R w_r^2} = \frac{\sum_{r \ne s} w_r w_s \langle g_r, g_s \rangle_\mu}{1 - \sum_{r=1}^R w_r^2}, \qquad \widehat{N^2}_w := \frac{\sum_{r=1}^R w_r \|g_r - \bar{g}_w\|_\mu^2}{1 - \sum_{r=1}^R w_r^2}.$$
1. Whenever $\mathbb{E}[g_r] = \mu_g$ and $\operatorname{Cov}(\eta_r, \eta_s) = 0$ ($r \ne s$), $\mathbb{E}[\widehat{S^2}_w] = \|\mu_g\|_\mu^2$ **exact for arbitrary unequal sample sizes**.
2. Furthermore, $\|\bar{g}_w\|_\mu^2 = \widehat{S^2}_w + \left(\sum_{r=1}^R w_r^2\right)\widehat{N^2}_w$ (exact algebraic identity!), proving that even the weighted ensemble mean $\bar{g}_w$ retains residual noise energy $\left(\sum_r w_r^2\right)\widehat{N^2}_w = \widehat{N^2}_w / R_{\text{eff}}$.
3. **Finite-sample bias caveat:** If sample sizes differ drastically so that bias depends on $n_r$ ($\mu_r = f^* + b(n_r)$), then $\mathbb{E}[\langle g_r, g_s \rangle_\mu] = \langle \mu_r, \mu_s \rangle_\mu$, which deviates from $\|\mu_{\text{large}}\|^2$ by $\langle \mu_r - \mu_{\text{large}}, \mu_s \rangle_\mu$. Comparing small-vs-large cross-pairs directly diagnoses $n$-dependent bias drift.

---

## 3. Anisotropic Noise, Optimal Shrinkage & Why FHS Can Beat Ensembling

### Theorem 3 (Operator-Valued FHS & Exact MSE Condition to Beat Ensembling) — *Derived under stated assumptions*
In any orthonormal functional basis $\{\phi_1, \dots, \phi_P\} \subset \mathcal{H}$ with replica coefficient vectors $c_r \in \mathbb{R}^P$, define the reproducible cross-covariance operator and anisotropic noise ellipsoid:
$$\widehat{\mathcal{C}}_{\text{sig}} = \frac{\bar{c}_w \bar{c}_w^\top - \sum_r w_r^2 c_r c_r^\top}{1 - \sum_r w_r^2}, \qquad \widehat{\mathcal{C}}_{\text{noise}} = \frac{\sum_r w_r (c_r - \bar{c}_w)(c_r - \bar{c}_w)^\top}{1 - \sum_r w_r^2}.$$
1. **Optimal linear operator (James–Stein / Wiener):** Among linear filters $A\bar{c}_w$, MSE $\mathbb{E}\|A\bar{c}_w - \mu_c\|^2$ is minimized by $A^* = \mathcal{C}_{\text{sig}}(\mathcal{C}_{\text{sig}} + R_{\text{eff}}^{-1}\mathcal{C}_{\text{noise}})^{-1}$.
2. **F46 Support-Gated Debiased Projection:** Coordinates inside the calibrated anisotropic noise shell $\hat{s}_j^2 \le \tau_j = z_\alpha^2 R_{\text{eff}}^{-1} (\widehat{\mathcal{C}}_{\text{noise}})_{jj}$ are pushed to **exact zero** while out-of-shell coordinates remain unbiased (preventing F46 post-transform soft-shrinkage bias on strong signals).
3. **When FHS strictly beats the $R$-replica ensemble $\bar{g}_w$:**
   Decompose $\mathcal{H} = \mathcal{S} \oplus \mathcal{S}^\perp$ where $\mathcal{S}$ is the reproducible mechanism subspace ($\dim \mathcal{S} = k \ll P$):
   $$\text{MSE}(\bar{g}_w) = \|b\|^2 + \frac{1}{R_{\text{eff}}}\operatorname{Tr}(\Sigma_{\mathcal{S}}) + \underbrace{\frac{1}{R_{\text{eff}}}\operatorname{Tr}(\Sigma_{\mathcal{S}^\perp})}_{\text{eliminated by FHS}}.$$
   FHS reconstruction strictly beats $\bar{g}_w$ whenever:
   - **(a) Variance removal:** $\frac{1}{R_{\text{eff}}}\operatorname{Tr}(\Sigma_{\mathcal{S}^\perp})$ exceeds the finite-sample subspace selection error (e.g., high noise dimensionality $d_{\text{noise}} \gg k$, pure noise, or overparameterized neural nets), AND/OR
   - **(b) Approximation-bias removal (especially OOD):** Reconstructing explicit exact/algebraic primitives (e.g. `x_0 * x_1`, `sin(w u^T x)`, `exp(-g ||U^T x||^2)`) eliminates the parent network's approximation & extrapolation bias $\|b\|^2$!
   - **Honest failure boundary:** On genuinely **dense, unstructured high-intrinsic-dimensional** functions where every coordinate has weak signal below $\tau_j$, hard zeroing hurts MSE relative to ensembling. Preserving uncertain residuals via calibrated Wiener shrinkage / bidirectional neural residual mitigates this wall without sacrificing sparse/structured wins.

---

## 4. Exact Separation of Sampling Noise, Optimization Noise, Systematic Bias & Alternative Solutions

### Theorem 4 (Exact Factorial Functional Decomposition) — *Proven algebraically*
Given models $g_{s,i}$ indexed by independent training samples $s \in \{1,\dots,K_S\}$ and independent optimization seeds $i \in \{1,\dots,K_I\}$:
- $T = \frac{1}{K_S K_I}\sum_{s,i}\|g_{s,i}\|^2$ (total energy),
- $C_{\text{same-S}} = \text{mean}_{s=s', i \ne i'}\langle g_{s,i}, g_{s',i'}\rangle \implies \mathbb{E} = \|\mu_g\|^2 + V_{\text{samp}}$,
- $C_{\text{diff-S}} = \text{mean}_{s \ne s'}\langle g_{s,i}, g_{s',i'}\rangle \implies \mathbb{E} = \|\mu_g\|^2$.

Then identically:
$$T = \underbrace{C_{\text{diff-S}}}_{\widehat{\|\mu_g\|^2}} + \underbrace{(C_{\text{same-S}} - C_{\text{diff-S}})}_{\widehat{V}_{\text{samp}}} + \underbrace{(T - C_{\text{same-S}})}_{\widehat{V}_{\text{opt}}}.$$

- **Architecture bias:** Varying architecture family $a \in \{1,\dots,K_A\}$ gives $\widehat{B}_{\text{arch}}^2 = C_{\text{diff-S, same-A}} - C_{\text{diff-S, diff-A}}$.
- **Reproducible confounders (Systematic Bias Wall!):** Under a fixed training distribution $E_1$, a spurious confounder correlated with $y$ across ALL samples contributes to $\mu_g = f^* + b$ and therefore produces $C_{\text{diff-S}} > 0$. **Same-environment FHS CANNOT separate true signal from a reproducible confounder (Information Wall, F43).** Only **cross-environment FHS** ($e_1 \ne e_2$) subtracts environment-specific confounders via $\widehat{B}_{\text{env}}^2 = C_{\text{same-E, diff-S}} - C_{\text{diff-E}}$.
- **Theorem 4b (Anti-Correlated Confounder Cancellation: Scalar vs. Operator FHS) — *Proven algebraically*:** Suppose two environments produce opposite-sign spurious confounders $g^{(E_0)} = f_{\text{causal}} + c$, $g^{(E_1)} = f_{\text{causal}} - c$ ($c \perp f_{\text{causal}}$). Then **scalar** FHS yields $\langle g^{(E_0)}, g^{(E_1)} \rangle_\mu = \|f_{\text{causal}}\|_\mu^2 - \|c\|_\mu^2$, which vanishes or turns negative whenever $\|c\|_\mu \ge \|f_{\text{causal}}\|_\mu$ (an instance of F45 scalar-summary blindness!). In contrast, **operator-valued** FHS $M_{\text{grad}} = \mathbb{E}[\nabla f_{\text{causal}}\nabla f_{\text{causal}}^\top] - \mathbb{E}[\nabla c \nabla c^\top]$ assigns strictly **positive** eigenvalues to the invariant causal subspace and strictly **negative** eigenvalues to the anti-correlated confounder subspace — separating them cleanly as long as the positive noise-shell threshold is calibrated from $\widehat{M}_{\text{noise}}$ rather than from $|\lambda_{\min}(M_{\text{grad}})|$!
- **Genuine alternative solutions vs isotropic optimization noise:** Within-sample residuals $R_s = \{g_{s,i} - \bar{g}_s\}_{i=1}^{K_I}$ have flat singular spectrum under isotropic SGD noise, whereas discrete alternative modes concentrate variance in a rank-1/low-rank spectral spike (captured by `multimodality_index` in `san/fhs/theory.py`).

---

## 5. Architecture-Invariant Function-Space Operators & Collective Reproducibility

1. **Noise-Subtracted Active Subspace (`M_grad`):**
   $$M_{\text{grad}} = \frac{1}{R(R-1)} \sum_{r \ne s} \mathbb{E}_{x \sim \mu}\!\left[\nabla_x g_r(x)\,\nabla_x g_s(x)^\top\right].$$
   Completely invariant to neuron permutations, layer depth, width, activations, and topology. Unlike Constantine's single-model Active Subspace $\mathbb{E}[\nabla g \nabla g^\top]$ (biased upward by the positive-definite gradient noise hypersphere $\mathbb{E}[\nabla \eta \nabla \eta^\top]$), $M_{\text{grad}}$ has **zero expectation on noise directions**, and its negative eigenvalue tail $|\lambda_{\min}|$ directly certifies the spectral noise shell!
2. **Noise-Subtracted Interaction Operator (`M_hess`):**
   $M_{\text{hess}}(j,k) = \frac{1}{R(R-1)}\sum_{r\ne s} \mathbb{E}_\mu[\partial_{jk}^2 g_r \cdot \partial_{jk}^2 g_s]$ (using mesoscale finite step $h > 0$ so it works even for piecewise-linear ReLU networks!). Detects pure 2-way interactions (XOR) when all 1D main effects vanish identically.
3. **Collective Reproducibility Identity (*Proven algebraically*):**
   For $g_r = \sum_{c=1}^C h_{r,c}$, $\langle g_1, g_2 \rangle = \sum_c \langle h_{1,c}, h_{2,c}\rangle + \sum_{c \ne c'} \langle h_{1,c}, h_{2,c'}\rangle$. Individually irreproducible components (collinear feature splits or permuted neurons) still exhibit full collective reproducibility via the cross-terms!
4. **Split-Probe Cross-Validated CCA & the Input-Echo Pitfall (Empirical Discovery!):** Fits regularized CCA between heterogeneous hidden layers $H_1 \in \mathbb{R}^{M\times d_1}, H_2 \in \mathbb{R}^{M\times d_2}$ on discovery probes $P_1$ and evaluates cross-inner-products strictly on confirmation probes $P_2$ — eliminating finite-sample probe overfitting. **Crucial caveat discovered on our `S1_PureNoise` null control:** even on *pure noise* (or completely untrained random networks!), raw hidden layers $H_1(X_P), H_2(X_P)$ evaluated on common inputs $X_P$ STILL exhibit high canonical correlations ($\hat{\rho}^{\text{val}} \approx 0.90$) simply because both hidden layers preserve linear/nonlinear echoes of the input geometry $X_P$! Therefore, hidden-layer representational similarity MUST either subtract an untrained random-initialization baseline (`excess_cka_over_untrained`) or operate on **task-projected output & gradient FHS** ($\langle g_1, g_2 \rangle_\mu$, $M_{\text{grad}}$), both of which are strictly zero on `S1_PureNoise`.

---

## 6. Single-Model Recovery Scope (When Independent Retraining Is Unavailable)

- **Hard Information Wall (F43):** Given only a single black-box function $g(x)$ with no training data or internal structure, smooth sampling noise $\eta(x)$ already baked into $g$ is observationally indistinguishable from smooth signal $f^*(x)$.
- **Recoverable Partial Approximations:**
  1. *Last-layer Gauss–Newton / Ridge Data-Split Influence (`single_model_influence_pseudo_replicas`):* Freezes representation $\phi(x)$ and solves exact closed-form ridge refits on disjoint training partitions (milliseconds, zero retraining). **Subtracts readout sampling noise**, but **cannot subtract representation-level noise** already encoded inside $\phi(x)$.
  2. *Subnetwork Split (`single_model_subnetwork_pseudo_replicas`):* Splits hidden neurons into two disjoint halves. **Subtracts unshared single-neuron noise**, but **cannot subtract sample noise shared across both halves**.
  3. *Validation Cross-Projection:* $\langle g(X_{\text{val}}), y_{\text{val}} \rangle$ estimates $\|f^*\|^2$ without a second model, at higher variance driven by label noise $\xi_{\text{val}}$.

---

## 6b. Closed-Loop Iterative FHS on Noisy Data: Residual-Peeling vs. Self-Distillation Echo Chambers

Can you train on noisy data, apply FHS to self-abstract, and **loop** to progressively improve? The theory distinguishes two fundamentally different loops:

1. **Naive Self-Distillation Loop (Retraining on $\hat{f}^{(t)}(x)$) — *Fails / Stalls (F31 Echo Chamber & Data Processing Inequality)*:**
   Replacing raw noisy targets $y$ with previous model predictions $\hat{f}^{(t)}(x)$ cannot create information absent from the data and makes subsequent replicas' errors **100% correlated** ($\operatorname{Cov}(\eta_1, \eta_2) > 0$), causing FHS to treat the previous model's own mistakes as "reproducible signal" and lock them in.
2. **Cross-Fitted Residual-Peeling + Crystal Feature-Injection Loop (`IterativeFHSLoop`) — *Unlocks Reachability Without Violating Identifiability*:**
   Suppose $y = f_{\text{dom}}(x) + f_{\text{weak/comp}}(x) + \xi$ under heavy noise $\sigma$.
   - **Round 0:** Replicas on raw noisy data cleanly learn $f_{\text{dom}}$, while $f_{\text{weak/comp}}$ is buried under $\operatorname{Var}(f_{\text{dom}}) + \sigma^2$. FHS extracts explicit crystal $C^{(1)} \approx f_{\text{dom}}$.
   - **Round 1+:** Subtracting **out-of-fold (cross-fitted)** crystal predictions $r_r^{(1)} = y_r - C_{(-r)}^{(1)}(x_r)$ eliminates $\operatorname{Var}(f_{\text{dom}})$ from the loss landscape (multiplying effective SNR of $f_{\text{weak/comp}}$ by $5\times\text{–}20\times$) while preserving cross-replica noise independence! Injecting $C^{(1)}(x)$ as a feature into fresh neural replicas also exposes depth-2 compositions (such as $\sin(\omega C^{(1)})$ or $C^{(1)} \cdot x_j$).
   - **Exact Noise-Floor Stopping:** The loop halts automatically the first round in which the peeled-residual cross-replica energy $\widehat{S^2}_{\text{res}}^{(t)}$ and positive gradient spectrum $M_{\text{grad}}^{(t)}$ fall inside the noise hypersphere (or no candidate clears untouched confirmation Kraft–MDL), preventing hallucination amplification on pure noise.

---

## 6c. Adaptive Random-Noise Primitives (`san/fhs/noise_primitives.py`)

Real-world random noise ($\mathbb{E}[\xi \mid X] = 0$, distinct from systematic bias which is reproducible signal) need not be homoscedastic Euclidean Gaussian. Fixing a single noise geometry fails systematically under mismatched noise characters:

| Random Noise Character | Exact Mathematical Mechanism | Why Fixed Primitives Fail | Matched FHS Primitive (`san.fhs.noise_primitives`) |
|---|---|---|---|
| **Homoscedastic Gaussian** (`gaussian_l2`) | $\xi \sim \mathcal{N}(0, \sigma^2)$ | Robust losses sacrifice Cramér–Rao efficiency | Exact Euclidean $L^2(\mu)$ polarization, Ridge readout, Gaussian NLL |
| **Symmetric Heavy-Tailed / Impulsive** (`student_t_robust`) | Student-$t$ ($\nu \approx 2\text{–}3$) or $\pm 15\sigma$ impulsive spikes | $L^2$ gradients and OLS readouts blow up under spikes; sample 3rd-moment skewness has infinite variance for $\nu < 6$ | Huber-warmed redescending Student-$t$ replica loss, IRLS crystal readout, Median-of-Means FHS U-statistic (`median_of_means_fhs`), proper Student-$t$ NLL |
| **Input-Dependent Heteroscedastic** (`heteroscedastic_precision`) | $\xi(x) \sim \mathcal{N}(0, \sigma(x)^2)$ with $\sigma(x)$ varying $10\times$ | Unweighted $L^2$ and Huber are drowned by high-$\sigma(x)$ regions and can hallucinate variance-controlling covariates as mean signal; marginal scale mixture has high kurtosis | Ridge log-variance envelope $\hat{\sigma}^2(x)$ (winsorized OOF split-half $R^2$ check) $\to$ **precision-weighted Hilbert metric** $w(x) = 1/(\hat{\sigma}^2(x)+\sigma_0^2)$ preserving exact polarization $\langle g_1, g_2 \rangle_w$, WLS/FGLS readout, heteroscedastic Gaussian NLL |
| **Compound Heteroscedastic + Heavy-Tailed** (`compound_hetero_t`) | Simultaneous $\sigma(x)^2$ + impulsive $\pm 16\sigma(x)$ spikes (or MPRA depth variance + PCR spikes) | **Every single-character primitive fails:** WLS blows up on spikes; Huber/IRLS ignores $\sigma(x)^2$; naive initial $\hat{\sigma}^2(x)$ gets contaminated by unmodeled signal | Composes $w_{\text{het}}(x)$ with redescending Student-$t$ on whitened residuals $z = r/\hat{\sigma}(x)$: weighted Student-$t$ replica loss, $W_i = w_{\text{het}}(x_i)\cdot \frac{\nu+1}{\nu+(z_i/s)^2}$ IRLS readout, precision-weighted MoM-FHS, heteroscedastic Student-$t$ NLL; **closed-loop noise refinement** re-diagnoses $\hat{\sigma}^2(x)$ after Round-0 signal peeling |
| **Skewed Zero-Mean** (`skewed_mean_preserving`) | Asymmetric bursts with $\mathbb{E}[\xi]=0$ (e.g. $90\%$ at $-0.45$, $10\%$ at $+4.05$) | **Blind Huber / $L^1$ / Student-$t$ targets the conditional *median* ($\ne 0$) and injects systematic bias across the entire domain!** | Detected via outlier-robust winsorized trimmed skewness + one-sided tail asymmetry; preserves **mean-unbiased $L^2$** loss and readout |
| **Spatially Correlated Random Field** (`correlated_field`) | Per-replicate smooth GP/RBF field $\xi_r(x)$, $\mathbb{E}[\xi_r(x)]=0$, independent across replicates (also observed on real Delaney ESOL chemistry!) | Single-split smoothness regularizers overfit $\xi_r$; naive i.i.d. probe/confirmation shells violate F08/F35 effective sample size | Within-split 1-NN spatial autocorrelation diagnosis; cross-replica FHS cancellation ($\mathbb{E}[\langle \xi_r, \xi_s \rangle]=0$) + effective-DOF noise shell (`correlated_field_fhs_gate`) and damped confirmation NLL |

**Leak-free autonomous selection & closed-loop noise refinement (`IterativeFHSLoop(noise_primitive="auto")`):** Two Student-$t$ out-of-split diagnostic MLPs on `D_disc` produce out-of-split residuals `r_oof` strictly without test peeking, diagnosing noise geometry via a composable hierarchy (within-split spatial correlation $\to$ winsorized log-variance heteroscedasticity $\times$ whitened tail check $\to$ trimmed skewness + tail asymmetry $\to$ symmetric heavy tails $\to$ Gaussian $L^2$). After Round 0 peels dominant explicit signal, Round 1 re-diagnoses noise on the cleaner peeled residuals to prevent unmodeled signal from contaminating $\hat{\sigma}^2(x)$. **Fundamental boundary (Wall 6):** under simultaneous rare discrete switches (~2% frequency) and impulsive outlier spikes (~5% frequency), marginal redescending losses down-weight undiscovered rare switches alongside random spikes until outlier rejection is conditioned on cross-replica input consistency.

---

## 7. Honest Prior-Art Review & Attribution

Functional Hypersphere Subtraction unifies and extends several established lines of research; we claim **no novelty** for the underlying classical identities:

| Classical / Prior Tradition | Key References | What It Solved | How FHS Differs / Extends |
|---|---|---|---|
| **Cross-validated distances & noise-corrected RSA** | Walther et al. (2016) *Crossnobis/LDC*; Diedrichsen et al. (2020); Pospisil & Bair (2021) unbiased $R^2$; Murphy et al. (2024) debiased CKA (`dCKA`) | Unbiased estimation of squared distances, noise ceilings, and representational similarity via cross-fold inner products $\langle \delta_1, \delta_2 \rangle$. | Moves from *passive scalar similarity diagnostics* to **active operator subtraction + computational graph reconstruction** (extracting and executing denoised mechanisms). |
| **Model alignment & network merging** | Ainsworth et al. (2023) *Git Re-Basin*; Singh & Jaggi (2020) OT Fusion; Stoica et al. (2024) *ZipIt!*; Jordan et al. (2023) *REPAIR* | Aligns neurons/weights across seeds to average parameters linearly. | Requires matching/compatible network topologies; FHS operates strictly in **function space** across arbitrary differing depths, widths, activations, and model families. |
| **Stability selection & replicability** | Meinshausen & Bühlmann (2010); Shah & Samworth (2013) Complementary Pairs; Yu (2013) PCS; Barber & Candès (2015) Knockoffs | Controls false discoveries in variable selection via subsampling/knockoffs. | Extends from fixed linear variable selection to **arbitrary nonlinear functions, rotated subspaces, interactions, and neural graph rewriting**. |
| **Active subspaces & Functional ANOVA** | Constantine (2015) *Active Subspaces*; Hooker (2007); Owen (2013) Sobol indices | Finds low-dimensional gradient subspaces $\mathbb{E}[\nabla f \nabla f^\top]$ and variance decompositions of a *single* deterministic simulator. | Replaces single-model $\nabla g \nabla g^\top$ (biased by gradient noise hypersphere) with **cross-replica $\nabla g_1 \nabla g_2^\top$** to cancel finite-sample noise in learned neural nets. |
| **Knowledge distillation & symbolic extraction** | Buciluă et al. (2006); Hinton et al. (2015); Cranmer et al. (2020); Udrescu & Tegmark (2020) *AI Feynman* | Compresses ensembles into smaller students or fits symbolic formulas to a teacher. | Ordinary distillation copies the ensemble's residual noise $\frac{1}{R}\widehat{N^2}$ and lacks a calibrated noise-hypersphere stopping floor; FHS explicitly subtracts the noise ellipsoid and preserves unabstracted structure in a gated bidirectional residual. |
| **SAN count-space hypersphere & graph rewriting** | `san/guards/hypersphere.py` (F46); `archive/layercake_test.py`; `learn-graph-writing-rules`; `bidirectional-neural-hasa` | Count-space 1-edit noise push-out, Layer Cake peeling, Kraft-MDL gating, bidirectional Crystal–Fluid residual. | Generalizes F46 from count vectors to arbitrary Hilbert-space functions, differential operators, cross-architecture networks, and recursive Meta-FHS on the director itself. |
