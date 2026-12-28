# Expanding Adversarial Self-Abstraction Toward a General Optimally Compressing Learner and Predictor

> **Scope and non-novelty notice:** Every theoretical component in this document—minimum description length (MDL), prequential coding, Kolmogorov structure functions / algorithmic minimal sufficient statistics, strictly proper scoring rules, causal/interventional identifiability, wake–sleep library learning, adaptive-validation control, and Bayesian optimal experimental design (Expected Information Gain)—is **established prior art** (cited in Section 5). Nothing here is claimed as a novel mathematical theorem or a universally superior learning algorithm. This note audits where the current `adversarial-self-abstractor` specification in [`MISSION.md`](MISSION.md) falls short of a general optimally compressing learner/predictor, and defines the concrete target extensions required.

---

## 1. Verdict: What the Current Principle Achieves—and Where It Stops Short

The current `adversarial-self-abstractor` principle in [`MISSION.md`](MISSION.md) and [`RUNBOOK.md`](RUNBOOK.md) combines four mechanisms:
1. **Generative and predictive emptiness ("whiten the black box"):** drive adversarial critics ($D_{\text{AI}}, D_{\text{kmer}}$) to AUROC $\to 0.50$ on $P(X)$ and drive the Residual Black-Box Hunter $r_{\text{BB}}(X) \to Y - f_{\text{bio}}(X)$ to $0$.
2. **Portfolio $\to$ Falsify $\to$ Compose:** evaluate mechanistically distinct hypotheses, discard those that fail to reduce residuals, and compose surviving orthogonal mechanisms.
3. **E2E-fed counterfactual diagnosis + reversible validation gating:** extract missing mechanisms without leaking held-out test splits.
4. **Epistemic vs. extraction triage + active design:** combine diverse black boxes (`|f_BB1 - f_BB2|`), rival white-box hypotheses (strong inference), and posterior parameter variance (`post_var`) to separate model walls from data walls.

In information-theoretic terms, **adversarial emptiness is a computationally bounded operational test of statistical sufficiency**—it pushes the residual code length $L(D \mid M)$ toward the irreducible noise floor within the capacity of the adversary. However, **as currently specified, it is not yet guaranteed to yield an optimally compressed predictive model** for three practical reasons:
- **It can under-compress (additive bloat):** without an explicit model description-length term $L(M)$ and downward refactoring/contraction moves, the loop stops at the *first* patchwork of mechanisms that empties the black box rather than the *shortest* unified law (and in the unconstrained limit, copying the black box into $f_{\text{bio}}$ satisfies emptiness with zero compression).
- **It can under-predict (black-box blindness):** stopping when $r_{\text{BB}} \to 0$ stops as soon as the structured model matches the black box's inductive bias and sample efficiency—not when all learnable structure has been extracted.
- **It can mis-generalize under shifts and interventions:** IID observational mean-residual emptiness ($Y - f_{\text{bio}}(X)$ under MSE) and AUROC do not guarantee calibrated conditional distributions $P(Y \mid X)$ or causal accuracy under interventions $P(Y \mid \text{do}(X))$.

---

## 2. Seven Required Expansions (Grounded in Existing Repo Evidence)

### 2.1 Explicit Description-Length Objective $L(M) + L(D \mid M)$ and Downward Compression Moves
Optimal two-part MDL / Kolmogorov model selection minimizes the *sum* of model complexity and data residual (Solomonoff, 1964; Rissanen, 1978; Barron, Rissanen & Yu, 1998; Vereshchagin & Vitányi, 2004; Grünwald, 2007):
$$J(M) = \underbrace{L(M)}_{\text{model code length (bits)}} + \underbrace{L(D \mid M)}_{\text{residual data code length (bits)}}$$
The parent repository's [`RESEARCH_SUMMARY.md`](../RESEARCH_SUMMARY.md) explicitly states $J(G) = L_{\text{supported}}(G) + \lambda C(G)$, whereas [`constructor.py`](constructor.py) and [`protein_dms/loop.py`](protein_dms/loop.py) currently execute a **one-way additive ratchet** (add motif, add ADM, add syntax, add residue pairs) gated only by validation error.
- **Expansion:** Score $L(M)$ explicitly (structure, parameter counts/precision, sparse index encoding, or prequential/Bayesian marginal likelihood code length) and alternate **expansion/extraction** passes with **compression/refactoring** passes (merging, pooling, low-rank factoring, pruning, or replacing redundant patches with a shorter shared mechanism) whenever total code length drops.

### 2.2 Breaking the Black-Box Ceiling (Adversary Blind-Spot Trap)
Empirically, [`WHITENING_SCOREBOARD.tsv`](WHITENING_SCOREBOARD.tsv) and [`README.md`](../README.md) already exhibit regimes where black-box adversaries fail to see genuine structure:
- **GP5d 170-bp enhancers ($N = 12\text{k}$):** both `f_BB1` (AUROC `0.4902`) and `f_BB2` (`0.4709`) remain at chance, whereas `Biophys v1` already achieves `0.5450`.
- **Domainome 1.0 `PF00046`:** `r_BB` reports `0.0000` remaining variance on 6 unseen human homeodomains even though test $r = 0.7431$ ($R^2 \approx 0.55$).
- **Sahu 80-bp binding:** `G_E2E` has `e2e_ceil_auc = 0.5909`, so feeding the constructor solely from `G_E2E` hides real sequence structure missed by `G_E2E`.
- **MR001 / MR004 ([`../README.md`](../README.md)):** end-to-end CNNs miss ~90% of rare mechanisms (`4/40`, `4/113`) under long-tailed masking.

When both black boxes fail to learn a signal, they can agree on the mean (`f_BB1 ≈ f_BB2`), causing both `r_BB` and epistemic disagreement to read zero—a **false-empty / false-consensus blind spot**.
- **Expansion:**
  1. Treat black-box distillation as **one** proposal channel alongside **direct data-residual structured discovery** (sparse screens, exact enrichment like `autoseed`, symbolic/compressive residual search) so the structured learner can surpass black boxes in sample-starved or rare-feature regimes.
  2. Calibrate stopping against the **irreducible experimental / replicate noise floor** $\sigma^2_{\text{noise}}$ (or Bayes entropy floor). If held-out error $\gg \sigma^2_{\text{noise}}$ while $r_{\text{BB}} \approx 0$, diagnose an **adversary blindness wall** rather than completion.
  3. **Escalate / co-evolve the adversary:** allow `r_BB` and $D_{\text{AI}}$ to condition on $M$'s extracted features and test structurally diverse adversary families.

### 2.3 Full Probabilistic Compression via Strictly Proper Scoring Rules
Fitting $r_{\text{BB}}(X) \to Y - f_{\text{bio}}(X)$ under MSE tests only the conditional mean $\mathbb{E}[Y \mid X]$, missing heteroscedasticity ($\text{Var}(Y \mid X)$), multimodality, and tail probabilities; AUROC ignores probability calibration. By the equivalence between lossless coding and strictly proper scoring rules (Dawid, 1984; Gneiting & Raftery, 2007; Grünwald, 2007), optimal compression corresponds to minimizing **expected log-loss (negative log-likelihood / prequential code length)** over the full joint or conditional distribution $P(X, Y)$.
- **Expansion:** Evaluate generative and predictive emptiness via **held-out log-loss / prequential bits** and joint critics distinguishing $(X, Y_{\text{real}})$ from $(X, \hat{Y} \sim P_M(Y \mid X))$ (or probability-integral-transform calibration), not marginal $P(X)$ AUROC and conditional-mean MSE alone.

### 2.4 Causal / Interventional and OOD Invariance as a First-Class Criterion
Models with identical observational $P(X, Y)$ on IID splits can diverge sharply under interventions $P(Y \mid \text{do}(X = x'))$ whenever features are correlated (Pearl, 2009; Peters, Bühlmann & Meinshausen, 2016).
- **Expansion:** Promote **interventional and out-of-distribution emptiness**—1-bp SNV/VEP calibration, unseen combinatorial orders (e.g., triple mutants), shifted backgrounds, and cross-homolog transfer—from a secondary metric to a co-equal gating criterion alongside observational fit.

### 2.5 Non-Local Structural Search and Adaptive-Validation Control
Single-step greedy validation gating (`val_mse` or `val_auc` must improve immediately on one fixed split) has two known limitations:
1. **Reachability barriers:** escaping strict local minima often requires **temporary expansion followed by coordinated rewrite and contraction** (as demonstrated in the parent repo's `REACHABILITY_TRAP` and `ANCHOR_PATHS` proofs in [`../README.md`](../README.md)). Strict single-step greedy gating rejects such multi-step transitions.
2. **Adaptive overfitting (reusable-holdout bias):** repeatedly testing many structural proposals against one fixed validation split leaks selection bits and overfits the validation set (Dwork et al., 2015).
- **Expansion:** Permit bounded multi-step expand-rewrite-contract proposals, and account for search complexity via **prequential MDL** (Dawid, 1984), **Bayesian marginal likelihood / variational free energy**, explicit **specification bit-costs** (Kraft inequality), or nested/reusable holdouts.

### 2.6 Hierarchical Library Learning and Amortized Compression Across Tasks
In [`constructor.py`](constructor.py), the automated loop searches a fixed set of 8–9 switches while open-ended primitive invention is delegated to an external LLM. Meanwhile, starting from scratch per domain avoids literature anchoring, but optimal compression across a family of related datasets $D_1, \dots, D_T$ requires amortizing shared structure into a **soft, revisable primitive library** $\mathcal{L}$ (Hinton & Zemel, 1993; Dayan et al., 1995; Ellis et al., 2021):
$$\min_{\mathcal{L},\, \{M_t\}} \; L(\mathcal{L}) + \sum_{t=1}^{T} \Big[ L(M_t \mid \mathcal{L}) + L(D_t \mid M_t) \Big]$$
- **Expansion:** Abstract recurring mechanisms (e.g., Boltzmann partition functions, 3D steric kernels, symmetries, compositional motifs) into a reusable library $\mathcal{L}$ that lowers $L(M_t \mid \mathcal{L})$ on new tasks while remaining soft and revisable so novel mechanisms are never blocked.

### 2.7 Batch Expected Information Gain (EIG) for Active Experimental Design
On real GRB2-SH3 combinatorial DMS data ([`protein_dms/README.md`](protein_dms/README.md)), unweighted pointwise strong-inference disagreement (`|H2 - H4|`) initially trailed random sampling because linear `H4` extrapolated to $-\infty$ on unfolded dead-floor mutants until manually weighted by Fisher sensitivity $4p(1-p)$.
- **Expansion:** Replace ad-hoc pointwise disagreement scores with **Batch Expected Information Gain (EIG)** (Lindley, 1956; Chaloner & Verdinelli, 1995; Houlsby et al., 2011; Kirsch, van Amersfoort & Gal, 2019; Rainforth et al., 2024):
  $$\arg\max_{X_{\text{batch}}} \; I\big(M;\, Y_{\text{batch}} \mid X_{\text{batch}},\, D\big)$$
  Equivalently, choose wide parallel batches (matching the concave-gain wide-batch theorem in [`reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md)) that maximize expected reduction in held-out predictive code length. Batch EIG naturally incorporates Fisher sensitivity, penalizes within-batch redundancy, and unifies parameter uncertainty (`post_var`) and rival-model strong inference (Platt, 1964) under a single information-theoretic objective.

### 2.8 Asymmetric Divergence Distillation (Mining What the Black Box Gets Right Without Copying Its Overfitting)
When a structured interpretable model $f_G$ and an end-to-end neural predictor $f_{\text{AI}}$ diverge on real data, **both models exhibit distinct false positives and false negatives in different regimes** (e.g., $f_G$ may have lower false negatives on canonical motifs while $f_{\text{AI}}$ has lower false positives via broader context). Distilling directly toward $f_{\text{AI}} - f_G$ copies $f_{\text{AI}}$'s overfitting and false positives, whereas mining raw residuals $Y - f_G$ mixes learnable mechanisms with irreducible assay noise.
- **Expansion:** Target residual feature discovery specifically to the **signed AI-Advantage Residual**—the subset of training observations where the black box is genuinely closer to ground truth $Y$ than the interpretable model is:
  $$\Delta_{\text{AI-win}}(x) = \operatorname{sign}\!\big(y - f_G(x)\big)\,\max\!\Big(0,\; \big|y - f_G(x)\big| - \big|y - f_{\text{AI}}(x)\big|\Big)$$
  Proposing compact, interpretable mechanisms against $\Delta_{\text{AI-win}}$ on discovery splits—and gating every addition strictly on an independent validation split—extracts genuine mechanisms that $f_{\text{AI}}$ discovered while filtering out black-box overfitting and preserving the complementary regimes where $f_G$ already outperforms $f_{\text{AI}}$. See [`divergence_residual_proposer.py`](divergence_residual_proposer.py).

### 2.9 Zero-Peeking Latent Evaluation, Exact Marginal Likelihood, and Multi-Scale Structural Sufficiency
For structured latent-variable models (such as 1D statistical-mechanics or semi-Markov spatial occupancy processes over individual molecules or sequences), two evaluation traps arise:
1. **MAP/Viterbi peeking artifacts:** Generating synthetic observations conditioned on hard MAP/Viterbi latent paths decoded from the same test observations leaks observation boundaries and introduces artificial step discontinuities that any multi-scale critic spots trivially, conflating inference artifacts with physical model error.
2. **Scalar-NLL vs. mesoscale-structure tension:** A strictly memoryless 1-step transition model can score nearly identically on per-position marginal log-likelihood while completely missing mesoscale spacing structure (such as regular array phasing), whereas adding a spacing potential $V(\ell)$ can dramatically reduce mesoscale adversarial divergence yet incur a tiny NLL trade-off if distinct sub-gap and spacer regimes are conflated.
- **Expansion:** Enforce **(a)** **zero-peeking forward generation** from $P(Z, Y \mid X, M)$ paired with **exact Forward-DP marginal likelihood** $\log \sum_Z P(Y, Z \mid X, M)$ (never conditioning test generation on test-data MAP paths), **(b)** **scale-resolved multi-branch critics** (short-range, mesoscale, and long-range) to pinpoint which physical length scale carries residual structure, and **(c)** **composite validation gating** combining marginal log-loss with multi-scale structural sufficiency so genuine mesoscale spacing potentials (e.g., semi-Markov $V(\ell)$ in [`divergence_residual_proposer.py`](divergence_residual_proposer.py)) are properly evaluated alongside local likelihood.

### 2.10 Domain-Agnostic Neural-to-Algebraic Self-Abstraction (Fusing FQW Geometry Triage, Extended Operator Algebra & Wake–Sleep MDL)
Selecting features from a static domain catalog (even a rich one) cannot invent genuinely new representational classes (e.g., discovering continuous rank-1 position-weight templates, order-2 pairwise couplings, periodic helical phasing, contiguous run-length exclusion, steric competition, or directional offset syntax without hardcoding domain primitives). Treating $f_{\text{AI}}$ only as a scalar prediction oracle also discards its internal differentiable geometry on the $\Delta_{\text{AI-win}}$ examples.
- **Expansion (implemented in [`neural_algebraic_abstractor.py`](neural_algebraic_abstractor.py) and [`unified_fqw_abstractor.py`](unified_fqw_abstractor.py)):**
  1. **Level-1 FQW Behavioral Quotienting & Blind Geometry Triage:** Enumerate a closed syntactic operator space `(symmetry × scope × pooling × gate)` and collapse behaviorally equivalent expressions (`|corr| ≥ 0.999` up to affine gauge) into a compact canonical catalog ($Q \ll N$). Profile $f_{\text{AI}}(X)$ directly from raw inputs (working on both smooth and piecewise-linear ReLU networks) to auto-detect involution/flip symmetry, locality, Jacobian FFT periodicity ($T$), contiguous run-length persistence, and 2nd-order epistasis.
  2. **Extended Universal Operator Algebra (8 complementary domain-agnostic families):**
     - `Order1Factor` (shift/involution-equivariant additive contraction + unified Boltzmann partition pooling / linear mean) & `Order2Factor(lag)` (double-centered Order-1-orthogonal pairwise coupling);
     - `PeriodicSpectralFactor` (phase-invariant Fourier power at learned continuous period $T$: helical phasing, codon/secondary-structure/array periodicity in $A$ parameters);
     - `RunLengthHomopolymerFactor` (differentiable contiguous tract $\prod_{j=0}^{k-1}\sigma(u^\top x_{i+j}+b)$ separating unbroken runs from matched-composition scattered decoys);
     - `PairwiseComposition` & `AsymmetricOffsetComposition` (directional relative-position syntax $A_a(b)\cdot A_b(b+\Delta)$, paired with 2-step distal-partner lookahead to cross zero-marginal reachability traps);
     - `CompetitivePartitionFactor` (Shea–Ackers steric competition $\exp(z_a)/(1+\exp(z_a)+\exp(z_b))$ for mutually exclusive repression/eviction);
     - `CenterSurroundFactor` (multi-scale DoG / spatial boundary edge contrast $\phi_{r_{\text{in}}}-\phi_{r_{\text{out}}}$ or $\phi(b+\delta)-\phi(b-\delta)$);
     - `SparseGlobalPairwiseFactor` (non-shift-invariant global additive + sparse 2D contact couplings).
  3. **Functional-divergence gradients $\nabla_X\big(f_{\text{AI}}(X) - G_{t-1}(X)\big)$ & 2nd-order discrete residual epistasis:** Differentiating the *divergence* cancels out already-discovered abstractions at single-coordinate resolution, while discrete double-mutation epistasis on $r(X) = f_{\text{AI}}(X) - G_{t-1}(X)$ works on ReLU networks and cancels 1D threshold saturation so held-out two-part MDL selects the true physical interaction lag.
  4. **Wake–Sleep two-part MDL refactoring:** Alternate Wake proposals with explicit Sleep compression moves (flank trimming, sparse Order-2 pair pruning, redundancy elimination, and template-similarity unification of sibling `Order1` branches into a single `Order2` operator) strictly minimizing held-out two-part/prequential MDL $L(D_{\text{val}} \mid M) + L(M)$.

---

## 3. Unified Target Principle and Fundamental Boundaries

Putting Sections 2.1–2.10 together, `adversarial-self-abstractor` embeds as the residual-extraction and verification engine inside a four-part general compressing learner:

1. **Unified Objective:** Minimize total two-part or prequential description length across observational and interventional data relative to a soft, revisable library $\mathcal{L}$:
   $$\min_{\mathcal{L},\, M}\; L(\mathcal{L}) + L(M \mid \mathcal{L}) + L_{\text{obs+int}}(D \mid M)$$
2. **Bidirectional Self-Abstraction (Expand $\leftrightarrow$ Compress):**
   - *Expand / extract* using **both** escalating black-box adversaries ($D_{\text{AI}}, r_{\text{BB}}$ on joint $(X, Y)$) **and** direct data-residual discovery, allowing multi-step temporary expansion across reachability traps.
   - *Compress / refactor* via merging, factoring, pruning, and library abstraction whenever total code length drops.
3. **Calibrated Stopping:** Certify completion only when adversaries are empty on observational **and** interventional/OOD distributions **and** held-out log-loss approaches the irreducible replicate noise floor; otherwise flag an **adversary blindness wall** or **data wall**.
4. **Closed-Loop Active Compression:** When remaining uncertainty is epistemic rather than representational, emit wide parallel experimental batches maximizing **Batch EIG** over rival structured hypotheses and diverse flexible models.

### Two Irreducible Theoretical Boundaries
Even with all seven expansions, two fundamental laws bound *any* learner—not design flaws of this framework:
1. **Computability / finite search:** Global Kolmogorov / MDL optimality is uncomputable in general (Solomonoff, 1964; Vereshchagin & Vitányi, 2004). Any real implementation achieves **compute-bounded optimal compression**—the shortest, best-predicting model reachable by its proposer/search budget.
2. **Finite-data identifiability:** No algorithm can compress or identify mechanisms absent from the observations; breaking observational equivalence classes requires new interventional data via the outer active-design loop.

---

## 4. Pragmatic Minimum Upgrade Path for `adversarial-self-abstractor`

For immediate empirical work targeting an optimally compressed predictive model, five additions capture most of the practical value:
1. Add an explicit **bit-cost score $L(M) + L(D \mid M)$** and a mandatory **compression/refactoring pass** (merge, factor, prune) after every extraction pass.
2. Never treat `r_BB = 0` as finished while held-out error exceeds the **experimental noise floor**; keep **direct data-residual discovery** active when black boxes are blind.
3. Mine black-box-to-interpretable upgrades on the **signed AI-Advantage Residual** $\Delta_{\text{AI-win}}$ (Section 2.8) and audit false positives, false negatives, and complementary wins separately for both models so $f_G$ absorbs what $f_{\text{AI}}$ gets right without copying its overfitting.
4. For latent-variable generative models, enforce **zero-peeking forward generation + exact marginal likelihood** alongside **scale-resolved multi-branch critics** (Section 2.9).
5. Gate upgrades on **held-out NLL + multi-scale structural sufficiency + interventional/OOD error** (not IID AUROC/MSE alone), and select follow-up libraries via **Batch EIG**.

---

## 5. References (Established Prior Art)

- Barron, A. R., Rissanen, J., & Yu, B. (1998). The Minimum Description Length Principle in Coding and Modeling. *IEEE Transactions on Information Theory*, 44(6), 2743–2760.
- Chaloner, K., & Verdinelli, I. (1995). Bayesian Experimental Design: A Review. *Statistical Science*, 10(3), 273–304.
- Dawid, A. P. (1984). Present Position and Potential Developments: Some Personal Views: Statistical Theory: The Prequential Approach. *Journal of the Royal Statistical Society: Series A (General)*, 147(2), 278–292.
- Dayan, P., Hinton, G. E., Neal, R. M., & Zemel, R. S. (1995). The Helmholtz Machine. *Neural Computation*, 7(5), 889–904.
- Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). The reusable holdout: Preserving validity in adaptive data analysis. *Science*, 349(6248), 636–638.
- Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021). DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning. *Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI 2021)*, 835–850.
- Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- Grünwald, P. D. (2007). *The Minimum Description Length Principle*. MIT Press.
- Hinton, G. E., & Zemel, R. S. (1993). Autoencoders, Minimum Description Length and Helmholtz Free Energy. *Advances in Neural Information Processing Systems (NeurIPS)*, 6.
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). Bayesian Active Learning for Classification and Preference Learning. *arXiv:1112.5745*.
- Kirsch, A., van Amersfoort, J., & Gal, Y. (2019). BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
- Lindley, D. V. (1956). On a Measure of the Information Provided by an Experiment. *The Annals of Mathematical Statistics*, 27(4), 986–1005.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Peters, J., Bühlmann, P., & Meinshausen, N. (2016). Causal inference by using invariant prediction: identification and confidence intervals. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 78(5), 947–1012.
- Platt, J. R. (1964). Strong Inference. *Science*, 146(3642), 347–353.
- Rainforth, T., Foster, A., Ivanova, D. R., & Bickford Smith, F. (2024). Modern Bayesian Experimental Design. *Statistical Science*, 39(1), 100–114.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica*, 14(5), 465–471.
- Solomonoff, R. J. (1964). A Formal Theory of Inductive Inference. Parts I and II. *Information and Control*, 7(1), 1–22; 7(2), 224–254.
- Vereshchagin, N. K., & Vitányi, P. M. B. (2004). Kolmogorov's Structure Functions and Model Selection. *IEEE Transactions on Information Theory*, 50(12), 3265–3290.
