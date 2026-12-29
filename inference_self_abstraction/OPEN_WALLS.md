# Open Walls & Unresolved Frontiers — Inference-Time Self-Abstraction

Following [`AGENTS.md`](../AGENTS.md), every remaining failure, proxy gap, negative finding, and open frontier is recorded explicitly with four fields: **Goal**, **Where I stopped**, **Clues toward a solution**, and **Likely unlock**.

---

## Wall 1: Coordinated 2-to-1 Inference-Time Rewrites (Residual Coarse Proxy Bloat in Track 1C)

- **Goal:** Achieve exact `2.0/2` mechanism recovery with `0.0` false edits and `0.000` anchor drift across 100% of seeds in Track 1C (`benchmark_synthetic_itsa.py`), even when coarse 1-variable proxies accumulate support earlier than the true 2-condition split.
- **Where I stopped:** Adding bidirectional conditional backward contraction (`_prune_stale_edits`) cleanly beat `ITSA_ExpandOnly` (`R²: 0.857 → 0.875`, `false_edits: 3.2 → 2.0`, `late_anchor_drift: 0.169 → 0.027`, `200-null FWER = 0.0%`), but on 2/5 seeds an early pair of coarse 1-variable proxies (`split_0_if_4`, `split_0_if_5`) partially absorbed the residual of `split_0_if_4_5`, leaving `rec = 1.6/2` and `false_edits = 2.0`.
- **Clues toward a solution:** Single-edit greedy promotion + single-edit pruning hits a classic 2-to-1 **reachability trap** (`basic_asa_greedy_reachability_trap`): neither adding `split_0_if_4_5` on top of both coarse proxies nor dropping one coarse proxy alone clears the full surcharge immediately.
- **Likely unlock:** Add **bounded 2-to-1 coordinated swap proposals** (`{split_g_if_i, split_g_if_j} ↔ {split_g_if_i_j}`) evaluated jointly inside the wormhole parallel bridge (`wormhole_inference_midpoint_no_barrier`).

---

## Wall 2: Sparse Structural ITSA vs. Dense Distributed Shift on Short Episodes (Track 2A-2 & Track 2B)

- **Goal:** Beat `Continuous_TTT` on real unseen human protein paralogs (`Domainome PF00046` & `PF00096`) and short Mozart/Haydn movements (~50 bars) **while** keeping `0%` stationary-null degradation.
- **Where I stopped:** Pure sparse 1-feature-at-a-time `ITSA_Full` achieved `0.0%` null FWER and lowest anchor drift, but trailed `Continuous_TTT` on real shifted $R^2$ (`0.477 vs 0.517` on `PF00046`, `0.376 vs 0.445` on `PF00096`) and real music NLL (`2.775b vs 2.726b`). Adding a 1-bit MDL-gated regime adapter (`ITSA_Hybrid`) closed Domainome (`0.514` on `PF00046`, **`0.449`** beating TTT on `PF00096`) and recovered `-0.020b` (`-0.035b` late-half) on real music with only `1.0%` (2/200) null switches and `0.000b` null NLL degradation—yet still trailed unconditional `Continuous_TTT` (`2.726b`) on real music because the G-test gate waits ~15–20 bars before firing.
- **Clues toward a solution:** Unseen protein paralogs and classical musical movements differ along **low-rank global latent regimes** (e.g., *Adagio* vs *Allegro* tempo/density vectors; domain-wide folding stability $\Delta G_0$ and slope) rather than 1–2 isolated coordinates.
- **Likely unlock:** Combine Timescale-3 **low-rank / mixture-of-regimes soft library** (`K = 3–5` learned regimes from Discovery movements or training protein families, costing only $\log_2 K \approx 2$ bits to switch at bar $t=4$!) with Timescale-2 sparse local splits for genuine rare exceptions.

---

## Wall 3: Non-Contact Allosteric/Binding Hubs in `GRB2-SH3` (`2VWF.pdb` Audit = `0.86×` Direct Contacts)

- **Goal:** Distinguish true direct 3D pairwise structural contacts (`< 8 Å`) from single-site folding-vs-binding gauge couplings during online inference on real combinatorial DMS data.
- **Where I stopped:** On 62,189 real unseen `GRB2-SH3` doubles, `ITSA_Full` jumped strictly causal $R^2$ from `-0.008` (additive) and `0.714` (Continuous TTT) to **`0.855`** (`cat_rate: 59.4% → 4.9%`, `0.0%` permuted-null FWER) by discovering the global 2-state Boltzmann folding law + `41` sparse pairs. However, an independent `2VWF.pdb` audit showed the 43 discovered non-adjacent pairs were **NOT enriched for direct `< 8 Å` 3D contacts** (`25.6%` vs `29.8%` background, `p = 0.78`), instead clustering strongly around hub residues **pos 27** and **pos 49**.
- **Clues toward a solution:** `GRB2-SH3` bPCA measures coupled folding + ligand binding (a **3-state thermodynamic law**). Fitting only a 2-state global sigmoid leaves a structured 3-state residual concentrated on binding-interface residues (`27`, `49`), which projects onto many distant pairs sharing those hub positions (`collision_rejection_does_not_identify_repair` in real biology!).
- **Likely unlock:** Add a **3-state coupled folding+binding global operator** (and/or single-site hub-interaction factorization `u_p * v_q`) to the candidate operator vocabulary before promoting arbitrary residue pairs, then re-audit remaining pairs against `2VWF.pdb`.

---

## Wall 4: Zero-Label Inference-Time Self-Abstraction Inside Continuous Neural / LLM Latent Spaces

- **Goal:** Extend `CEGAR-ITSA` and `SignedAutoseedAnomalyDetector` from discrete/tabular feature spaces and symbolic music/protein streams to **real-time inference inside deep neural networks and LLMs** (generalizing `autoseed-text-detect/run_inference_steering.py` from static steering to collision-triggered local de-abstraction).
- **Where I stopped:** Current empirical validation covers exact zero-label CEGAR and Signed Autoseed-Anomaly on controlled synthetic tasks (Track 1A/1B) plus strictly causal online prequential streams on real proteins and music (Track 2A/2B). Live zero-label collision-triggered de-abstraction inside a frozen LLM or genomic CNN (`PWM500` / `K562 lentiMPRA`) remains pending.
- **Clues toward a solution:** In a frozen LLM or genomic CNN, multi-layer representation disagreement, token-dynamics `Autoseed-Anomaly` craters (`autoseed-text-detect`), and 3D steric filter-overlap violations (`TFin3D`) supply cheap zero-label collision triggers at inference time.
- **Likely unlock:** Attach a lightweight `SignedAutoseedAnomalyDetector` on intermediate activations/token-dynamics streams and evaluate targeted test-time compute allocation (e.g., triggering symbolic verification or expanded 3D steric evaluation only on colliding tokens/sequences) on locked VEP/reasoning scoreboards.

---

## Wall 5 (Unsolved Generalization of Problem 1): Tight Correlated Adaptive-Trajectory FWER Bounds

- **Goal:** Replace the conservative Kraft/union-bound selection-bit surcharge $s_t = \log_2(2 M_t / (\alpha w_t))$ in [`MATH_PROBLEMS_SOLVED.md`](MATH_PROBLEMS_SOLVED.md) with a **tight trajectory-dependent bound** that exploits strong correlation among overlapping structural proposals across ping-pong rounds while retaining exact finite-sample FWER $\le \alpha$.
- **Where I stopped:** We proved exact anytime FWER conservation for arbitrary adaptive sequences using telescoping Kraft weights $w_t = \frac{1}{t(t+1)}$ (`telescoping_kraft_sum_strict_lt_one`, `pingpong_kraft_fwer_bound`, empirically `0.6%` FWER at $\alpha = 5\%$ across 500 null 20-round trajectories). However, on correlated candidate pools (e.g., hundreds of overlapping k-mers or nested splits), the union bound over $M_t$ is overly conservative (`0.6%` vs `5%`), sacrificing power on weak genuine signals.
- **Clues toward a solution:** The tightness gap comes from treating correlated candidates as independent (`log2 M_t`) and ignoring low stability / low mutual information $I(G_T; D_{\text{val}})$ of sparse MDL-gated updates.
- **Likely unlock:** Combine Gaussian-width / Dudley entropy covering numbers (replacing $\log_2 M_t$ with effective log covering number $\log_2 M_{\text{eff}}$) or **Reusable Holdout / Thresholdout / mutual-information bounds** (Dwork et al. 2015; Russo & Zou 2016) with empirical-null max-statistic calibration inside each ping-pong round.

---

## Wall 6 (Unsolved Generalization of Problem 2): Non-Isotropic & Singular (Watanabe RLCT) Fluid-vs-Crystal Crossover

- **Goal:** Extend the exact closed-form Fluid-vs-Crystal phase boundary $\frac{d}{2}\log_2(1 + S/d) - \frac{s}{2}\log_2(1 + S/s) = \log_2\binom{d}{s} - b_{\text{sw}}$ from isotropic regular linear shifts to **strongly correlated covariates and singular nonlinear models** (neural nets, multi-state Boltzmann mixtures, low-rank factorizations $UV^\top$).
- **Where I stopped:** In the isotropic Gaussian/Laplace regime, the exact closed-form crossover is solved and verified (`96.7%` = `29/30` Monte Carlo phase agreement in [`verify_fluid_crystal_phase.py`](verify_fluid_crystal_phase.py), plus 9 Lean 4 theorems in [`PingPongAndFluidCrystal.lean`](proofs/PingPongAndFluidCrystal.lean)). Beyond regular isotropic shifts, the Fisher matrix becomes ill-conditioned or singular, so $\frac{s}{2}\log_2 m$ overcounts flat parameter directions (as already proved in `crude_bic_overcounts_flat_directions` in `MetaLearningTheory.lean`).
- **Clues toward a solution:** For correlated regular models with empirical covariance eigenvalues $\{\lambda_j\}$, the Fluid log-det generalizes immediately to $\frac{1}{2}\sum_{j=1}^d \log_2(1 + \tau^2 \lambda_j / \sigma^2)$ (effective dimension $d_{\text{eff}}(\tau)$). For singular nonlinear models, Watanabe (2009) showed asymptotic free energy replaces $s/2$ with the **Real Log Canonical Threshold $\lambda_{\text{RLCT}} \le s/2$**.
- **Likely unlock:** Estimate $\lambda_{\text{RLCT}}$ (e.g., via WBIC or local Laplace/sMCMC curvature) for structured biophysical operator classes and test whether plugging $\lambda_{\text{RLCT}}$ into $\Delta_{\text{vol}}$ accurately predicts the Fluid-vs-Crystal phase boundary on nonlinear neural and 3-state Boltzmann shifts.
