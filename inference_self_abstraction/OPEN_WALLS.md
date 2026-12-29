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

## Wall 3 (Resolved — 2026-12-29): Non-Contact Allosteric/Binding Hubs in `GRB2-SH3` → 3-State Physics Flips Blind 3D PDB Contacts

- **Goal:** Distinguish true direct 3D pairwise structural contacts (`< 8 Å`) from single-site folding-vs-binding gauge couplings during online inference on real combinatorial DMS data.
- **Resolution (`benchmark_wall3_3state_pdb_itsa.py`, `WALL3_WALL4_REPORT.md`):** Implemented exact 3-state coupled folding+binding thermodynamics ($p_{FB} = 1 / (1 + e^{\Delta G_b}(1 + e^{\Delta G_f}))$) with adaptive MDL site-to-mutation capacity strictly causally across three real DMS proteins with blind PDB audits (`ZERO` PDB labels):
  - **`GRB2-SH3` (`2VWF.pdb`, 62,189 doubles):** Blind Top-20 `< 8 Å` contact precision jumped **`3.3×`** (`15.0% → 50.0%`, `1.81×`, `Fisher p = 0.0267`), causal $R^2$ rose `0.8387 → 0.8560`, `rare_RMSE` dropped `0.708 → 0.591`, and the learned binding axis blindly identified the crystallographic peptide-ligand interface (`2VWF` Chain B `AUROC = 0.683`).
  - **`PDZ3` (`1BE9.pdb`, 5,010 doubles):** Blind Top-20 `< 8 Å` contact precision jumped **`2.2×`** (`25.0% → 55.0%`, `2.98×`, `Fisher p = 2.6e-4`), with blind CRIPT ligand-interface `Prec@K = 42.1%` (`1.86×`, `AUROC = 0.585`).
  - **`GB1` (`2QMT.pdb` / `1FCC.pdb`, 60,000 doubles):** Causal $R^2$ rose `0.9276 → 0.9435`, `rare_RMSE` dropped `0.558 → 0.443`, maintaining `65.0%` Top-20 `< 8 Å` contacts (`2.58×`, `p = 1.7e-4`) and blind IgG-Fc interface `AUROC = 0.629`.
  - **Null control:** `0/3` false pairs (`0%` FWER) across centered residual-permuted nulls on all three proteins.
- **Remaining subtle boundary:** At small $N$ (`PDZ3`, `5,010` doubles), the richer 3-state site operator trades `-0.022` early causal $R^2$ (`0.704` vs `0.726`) for the `2.2×` mechanistic PDB contact gain.

---

## Wall 4 (Substantially Resolved — 2026-12-29): Zero-Label Inference-Time Collision Routing & Selective De-Abstraction

- **Goal:** Extend zero-label `CEGAR-ITSA` and `SignedAutoseedAnomalyDetector` to real neural/symbolic test-time compute routing BEFORE observing any ground-truth label $y_t$.
- **Resolution (`benchmark_wall4_zero_label_routing.py`, `WALL3_WALL4_REPORT.md`):** Built `ZeroLabel_ITSA_CollisionRouter` combining unsupervised Signed `Autoseed` craters, regulator clash / RC strand asymmetry / motif-break contradictions, and lightweight Crystal epistemic disagreement, evaluated strictly zero-label across three real/complex domains:
  - **Real Human `K562 lentiMPRA` (Fold 10, `93.7×` compute ratio):** Beats all zero-label baselines on `AURC_R2` (`0.2955` vs `0.2886` Epistemic, `0.2826` Random, `0.2814` Magnitude), `@20%` test $R^2$ (`0.2664` vs `0.2539`), `top10_RMSE`, and `cat_err` (`7.9%`).
  - **Real Mozart & Haydn Quartets (18,528 test tokens, `172.7×` ratio):** Captures **`48.9%`** of the full 43.7k-param GRU LM gain at `30%` token escalation (`1.58×` Random `30.9%`, `1.42×` Entropy-Only `34.4%`), driven specifically by Signed `Autoseed` context craters (`48.7%`).
  - **Real-JASPAR2024 Epistatic `PWM500` (`71.6%` epistasis):** Highest zero-label epistatic detection (`AUROC = 0.612` vs `0.533` Magnitude & `0.498` Epistemic) and lowest rare-switch RMSE (`1.372` at `20%`, `1.322` at `30%` — beating 100%-budget heavy `1.331`!), with `5.2%` clean-null FPR.
- **Remaining frontier:** Extending zero-label collision routing from enhancer CNNs and music LMs to multi-step chain-of-thought LLM reasoning benchmarks (`GSM8K` / symbolic proof search) and combining magnitude + structural collision into a single Pareto-optimal hybrid router.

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
