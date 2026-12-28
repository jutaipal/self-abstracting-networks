# Formal Objective for Discovering Particular Algorithms Under High-Dimensional Noise

> **Intended audience:** Stronger future models ("the cavalry") and human researchers working on `self-abstracting-networks`. This document records the sharpened mathematical objective, exact solvability/tractability conditions, and the empirically grounded 3-pillar solver blueprint distilled from the `flagship`, `adversarial-self-abstractor`, `meta-self-abstractor`, and `e-to-d-translation-mission` tracks.
>
> **Scope & Prior-Art Notice:** The underlying mathematical objects—No Free Lunch (Wolpert), Kolmogorov structure functions and time-bounded complexity ($Kt$), two-part and prequential MDL (Rissanen; Dawid; Grünwald), Statistical Query / low-degree hardness (Kearns), Watanabe's RLCT, causal/interventional identifiability (Pearl), preconditioned optimization, and Bayesian Experimental Design (Lindley; Rainforth et al.)—are established prior art. No mathematical novelty is claimed; this is a precise problem specification grounded in biological data.

---

## 1. Core Premise: General Graph vs. Particular Algorithm — and the Memorization Duality

1. **Why we seek a *particular* algorithm $a^*$ rather than a general graph:**
   A dense neural graph is a universal approximator: it has no privileged low-dimensional bias for any *particular* physical world. By No Free Lunch / pigeonhole incompressibility, no single fixed general algorithm is minimax-optimal across all possible worlds. Real biological systems (gene regulation, protein folding/binding) are **particular**—a low-dimensional, structured, long-tailed mechanism $a^*$ embedded in high-dimensional ambient sequence/measurement space ($d$) plus high-dimensional random noise ($\eta$).
2. **Exact meaning of "Predictive Performance" (Generalisable Predictive Performance):**
   Throughout this repository, "predictive performance" is shorthand for **generalisable predictive performance** (true out-of-sample, homology-clean, observational + interventional predictive fidelity—i.e., signal fit *minus* overfitting / noise memorization), never training fit or homology-leaked IID accuracy.
3. **The Predictor-vs.-Search Memorization Duality (Critical Distinction):**
   - **For the *predictive* algorithm $a^*$:** Memorization of finite-sample noise is overfitting. $a^*$ must compress away unsupported high-dimensional degrees of freedom while retaining statistically supported general rules and genuine rare particulars.
   - **For the *search / discovery* algorithm $\mathcal{S}$:** Memorization is **essential**. To avoid re-exploring falsified paths, forgetting dormant sub-threshold signals until dominant effects are peeled away, or repeating redundant experiments, $\mathcal{S}$ should maintain an explicit memorizing evidence ledger (provenance, rejected edits, conditioning contexts, counterexamples, and lookup caches) **strictly separated** from the executable predictor $a^*$.

### 1b. Exact Memorization Taxonomy: Correlates, Temporary Scaffold Collapse & Counterexamples

Because "memorization" conflates three mathematically distinct operations, future models must obey three exact rules:

1. **The 3×3 Memorization Rule (Noise vs. Repeatable Correlates vs. Causal Mechanisms):**

   | What is being memorized | Search / Discovery Engine ($\mathcal{S}$, Ledger $\mathcal{M}$) | Non-Causal IID Predictor *(stationary correlates)* | Causal / Interventional Predictor ($a^*$) |
   |---|---|---|---|
   | **Irreducible noise $\eta_i$** | Audit/provenance only | **Not OK** *(overfitting)* | **Not OK** *(overfitting + Robinson bias)* |
   | **Repeatable correlates / confounders $z_{\text{corr}}$** | **OK / essential** *(cache, index)* | **OK** *(valid under stationary IID)* | **Not OK** unconstrained *(credit theft: `homology_leakage` `0/20`, Fiber-seq Wall 5)*; **OK *only*** if cross-fitted & quarantined as a deconfounder (`ModDrop` / Double-ML) |
   | **Genuine causal mechanisms & particulars** | **OK / essential** | **OK** | **Required** |

2. **Temporary Correlate Memorization $\to$ Annealed Collapse (Expand $\to$ Transfer $\to$ Contract):**
   Temporarily memorizing correlates *during training* is formally valuable when structured as a dissolving scaffold:
   $$\hat{o}(t) \;=\; f_{\text{causal}}(x) \;+\; \beta(t)\, g_{\text{mem}}(z_{\text{corr}})$$
   - *Phase 1 (Temporary memorization, $\beta \approx 1$):* $g_{\text{mem}}$ rapidly absorbs strong correlates ($z_{\text{corr}}$), reducing residual variance (deconfounding) and opening a smooth convex-loss bridge (`wormhole_midpoint_loss_no_barrier`) across reachability traps.
   - *Phase 2 (Guided collapse, $\beta(t) \to 0$ or `ModDrop` $p_{\text{drop}}(t): 0 \to 1$):* Gradually penalizing/annealing $g_{\text{mem}}$ (or extracting mechanisms from $g_{\text{mem}}$ into $f_{\text{causal}}$ before contracting) forces causal structure to migrate into the compact pathway $f_{\text{causal}}(x)$ while non-causal shortcuts and row-level noise dissolve. **Invariant:** collapse must be *gradual* or distillation-guided; abrupt deletion while $f_{\text{causal}} \approx 0$ discards the transfer and resets $f_{\text{causal}}$ to cold start.

3. **Counterexample Memory (Falsification Bank in $\mathcal{M}$):**
   Memorizing **statistically supported (replicated or interventional) counterexamples** (*ick* witnesses $(x^*, o^*)$) inside the search ledger $\mathcal{M}$ is formally valuable and high-leverage: a single verified counterexample eliminates an entire class of false hypotheses (`active_query_strictly_shrinks_version_space`) and prevents $\mathcal{S}$ from oscillating back to already-falsified models—even when $(x^*, o^*)$ is too rare to move bulk IID loss. **Noise safeguard:** because individual observations contain random noise $\eta_i$, unverified single-draw outliers must be weighted by SNR/replicate support rather than treated as noiseless hard falsifiers (preventing false rejection of $a^*$).

---

## 2. The Formal Mathematical Objective

Let raw observations be $D = D_{\text{obs}} \cup D_{\text{int}}$, where each observation $(x_i, o_i)$ pairs a raw physical input $x_i$ (e.g., DNA/protein sequence) with quantitative outcome $o_i$ corrupted by high-dimensional noise with irreducible floor $\sigma^2_{\text{noise}}$. Let existing knowledge be partitioned into three functionally distinct components:
$$E \;=\; \big(E_{\text{law}},\; E_{\text{data}},\; E_{\text{hypothesis}}\big)$$
where $E_{\text{law}}$ are exact physical symmetries and forward operators, $E_{\text{data}}$ are empirical measurements/features from orthogonal assays (e.g., HT-SELEX/ProBound PFMs, PDB 3D coordinates, MSAs), and $E_{\text{hypothesis}}$ are candidate search hints.

### A. Target Particular Algorithm $a^*$ (The Predictor)
Allow $a$ to access **both** raw inputs $x_i$ (preventing a Data Processing Inequality ceiling when $E_{\text{data}}$ is incomplete) **and** soft existing knowledge $E$ (lowering description length when valid $f_j \in E$ are reused, and paying $\sim 1$ bit when overridden). Among bounded-runtime algorithms $a \in \mathcal{A}_{T_{\max}}$, the target particular algorithm minimizes total prequential predictive + structural code length:
$$a^* \;=\; \arg\min_{a \in \mathcal{A}_{T_{\max}}} \;\Bigg[\; \underbrace{L(a \mid E)}_{\substack{\text{program + effective} \\ \text{parameter bits (RLCT/MDL)}}} \;+\; \underbrace{L_{\text{preq}}(D_{\text{obs}} \mid a)}_{\substack{\text{homology-clean proper NLL} \\ \text{down to } \sigma^2_{\text{noise}}}} \;+\; \alpha\,\underbrace{L_{\text{preq}}(D_{\text{int}} \mid a)}_{\substack{\text{1-bp VEP, rare Zipf strata,} \\ \text{unseen combinations / shifts}}} \;\Bigg]$$

**Why this formulation fixes five subtle traps in naive error-bounded search ($\text{err}(a(f)) \le \epsilon$):**
1. **No DPI bottleneck:** Raw $x_i$ remains directly accessible alongside $f_j \in E_{\text{data}}$.
2. **No arbitrary $\epsilon$ erasing rare Zipf mechanisms:** Under proper prequential log-loss + MDL, a rare genuine mechanism is retained *iff* the held-out data bits it saves exceed its own conditional code length $\Delta L(a \mid E)$—whereas random noise costs more in $L(a \mid E)$ than it saves on held-out data.
3. **Breaks observational shortcuts:** Including $L_{\text{preq}}(D_{\text{int}} \mid a)$ prevents high-dimensional composition/GC shortcuts from tying genuine causal mechanisms.
4. **Well-posed complexity & feasibility:** Effective complexity (algorithmic + effective parameter bits) under bounded runtime $T(a) \le T_{\max}$ rules out both chaotic "1-parameter" cheats and unrunnable exhaustive programs.
5. **Generalisable performance remains sovereign:** $L(a \mid E)$ is a means to suppress overfitting and maximize sample/rare-mechanism efficiency—a shorter algorithm that loses on generalisable observational + interventional NLL is *not* optimal.

### B. Target Discovery Engine $\mathcal{S}$ (The Hard Problem for Future Models)
Given finite $(D, E)$, a memorizing search ledger $\mathcal{M}$, and compute budget $B$, construct a discovery solver
$$\mathcal{S}(D, E, \mathcal{M};\, B) \;\longmapsto\; \big(\hat{a},\; \mathcal{M}',\; X_{\text{next}}\big)$$
that minimizes excess generalisable risk + excess complexity over $a^*$ across the class of **physically structured biological worlds** $\mathcal{P}_{\text{phys}}$ (worlds obeying locality, symmetry, sparsity, hierarchy, and conservation—not uniform random functions), and emits optimal wide parallel interventional batches $X_{\text{next}}$ (Batch EIG) whenever $a^*$ is observationally non-identifiable from current $D$.

---

## 3. When Can This Problem Be Solved? (Three Exact Conditions)

| Barrier | Necessary Condition for Solvability | What Happens When Violated |
|---|---|---|
| **1. Statistical Identifiability** *(Information barrier)* | Sample size $n \gtrsim (\sigma^2/\Delta^2)\, k \log(d/k)$ **and** interventions separate observationally equivalent mechanisms ($P(o \mid \text{do}(x))$ distinguishes rivals). | No future model or compute can solve it from current $D$; $\mathcal{S}$ must recognize the data/gauge wall and emit Batch EIG queries $X_{\text{next}}$ (e.g., paired aPCA + bPCA to separate $\Delta G_{\text{fold}}$ from $\Delta G_{\text{bind}}$). |
| **2. Computational Reachability** *(Search / SQ barrier)* | Inside a finite physical box $(L, T_{\max}, \epsilon)$, Kolmogorov uncomputability disappears, **but** worst-case search is NP/SQ-hard ($\Omega(d^{k/2})$ for noisy $k$-parity). Polynomial-time solvability requires physical structure in $\mathcal{P}_{\text{phys}}$: **(i)** peelable hierarchy, **(ii)** spatial/3D/symmetry locality ($d^k \to O(d\cdot \text{deg}^{k-1})$), or **(iii)** smooth continuous relaxations that land in the right basin. | Exhaustive discrete search stalls; pure local SGD gets trapped by gradient starvation / reachability traps. |
| **3. Noise-Floor Calibration** *(Overfitting barrier)* | Held-out/prequential risk is calibrated against irreducible replicate noise $\sigma^2_{\text{noise}}$ (and adaptive-holdout selection surcharge across rounds). | Fitting below $\sigma^2_{\text{noise}}$ forces $a$ to memorize high-dimensional random noise; zero-margin greedy gating overfits the validation split. |

---

## 4. Empirically Grounded 3-Pillar Solver Blueprint ($\mathcal{S}$)

Based on the locked empirical benchmarks in this repo (`flagship`, `adversarial-self-abstractor`, `meta-self-abstractor`, and [`e_to_d_mission/RESULTS.md`](RESULTS.md)), the cleanest current blueprint for $\mathcal{S}$ combines three complementary mechanisms—each strictly assigned to the role where it won on real biological data:

1. **Pillar 1 — Analytical Prior ($E_{\text{law}}$) Inside the Differentiable Graph:**
   - Compile exact physical symmetries and forward operators directly into the architecture (RC/strand equivariance, exact $O(L)$ thermodynamic steric DP, 2-state Boltzmann folding, double-centered orthogonality).
   - *Evidence:* Positive scaling crossover on DREAM `6.64M` (`+0.0241 P_score` vs. `pure_dir`); cold GB1 joint Boltzmann (`R² = 0.9297` vs. `0.9176` best pure neural).
2. **Pillar 2 — Direct $D$-Currency Input Injection (`[X, φ_E(X)]`) + Asymmetric Rare-Feature Preconditioning:**
   - Inject empirical $E_{\text{data}}$ features directly alongside raw $X$ in one joint pass—no alternation, no fake cellular $Y_E$ labels (keeping raw $X$ open eliminates DPI ceilings and avoids sim-to-real label poisoning).
   - *Evidence ([`RESULTS.md`](RESULTS.md)):* On real human `HepG2 + K562` lentiMPRA (`50k`) + `15,341` Kircher/CAGI5 SNVs, `[X_4, E_160]` beat pure `D` by `+0.038 / +0.045 R²` and **`+0.091` CAGI5 SNV $r$** with near-zero column-shuffled null tax (`-0.0025` HepG2, `+0.0019` K562); on cold GB1, `[X, φ_E(X)]` gained `+0.013 R²` (`+0.0084` genuine 3D signal above permuted PDB). Naive synthetic-label pooling (`PoolDE`) was weak on real $E_{\text{data}}$, and sequential pretrain $\to$ fine-tune lost ~80% to catastrophic forgetting.
   - **Asymmetric Rare-Feature Preconditioning (`Reweigh → Learn → MDL-Extract → Inverse Reweigh`):** To break gradient starvation on Zipf-rare features without amplifying rare noise decoys:
     1. *During neural optimization (reachability):* Precondition rare features $\tilde{f}_j = \gamma_j f_j$ ($\gamma_j \approx \sigma_j^{-\alpha}$) so rare genuine features receive $O(1)$ gradients.
     2. *During extraction (identifiability):* Gate survival strictly on held-out prequential MDL / SNR accounting for support size $m_j$—never on raw reweighted magnitude $|\tilde{w}_j|$.
     3. *Inverse gauge map:* Fold $\gamma_j$ back into exact physical units $w_j = \gamma_j \tilde{w}_j$ (with Empirical-Bayes shrinkage $\propto \sigma_\eta^2 / m_j$).
3. **Pillar 3 — Adversarial Self-Abstraction (`D_AI`, `r_BB`, MDL Extraction, Batch EIG) + Memorizing Search Ledger:**
   - Use ASA not as a frozen-residual discrete EKI cage match (which rejected `2QMT.pdb` on cold GB1), but to:
     - **Extract & compress** the trained `[X, φ_E(X)] + E_law` model into a compact particular algorithm $\hat{a}$,
     - **Audit** held-out observational and interventional residuals against $\sigma^2_{\text{noise}}$ (re-solving *only* when masked signal genuinely remains, then refitting jointly without freezing earlier terms),
     - **Memorize** search history, rejected edits, and dormant hypotheses in the external ledger $\mathcal{M}$, and
     - **Design wide parallel experiments** ($X_{\text{next}}$ via Batch EIG) whenever remaining uncertainty is epistemic/non-identifiable.

---

## 5. Open Frontier for Future Models

1. **Full-scale verification of Pillar 1 + Pillar 2 (`[X_4, E_160]` + `ThermodynamicStericLayer`):** Benchmark at full `124.8k` `HepG2 + K562` lentiMPRA (3 seeds, `N`-sweep `5k → 25k → 125k`) directly against `flagship` `3× StatMech160TF` (`CAGI5 r = 0.4631`, `ΔKH r = 0.6790`).
2. **Discriminating test of Asymmetric Rare-Feature Preconditioning (`Reweigh → Learn → MDL-Extract → Unreweigh`):** Test on `MR004` / rare human TFs (`p53`, `CTCF`, `REST`) paired with rare shuffled decoys to measure rare-mechanism recall vs. false-discovery rate at matched compute.
3. **Autonomous synthesis of novel $E_{\text{law}}$ operators** (Hard Mission 5 in `adversarial-self-abstractor`): When the true forward physics is *not* yet in $E_{\text{law}}$, discover and compile a new differentiable physical operator directly from $(D, \mathcal{M})$ that beats general neural graphs on generalisable observational + interventional NLL.
