# Open Walls & Unresolved Frontiers — Inference-Time Self-Abstraction

Following [`AGENTS.md`](../AGENTS.md), every remaining failure, proxy gap, negative finding, and open frontier is recorded explicitly with four fields: **Goal**, **Where I stopped**, **Clues toward a solution**, and **Likely unlock**.

---

## Wall 1 (Resolved — 2026-12-29): Entrenched Wrong-Basis Crutches in Track 1C → Closed via Shatter-and-Recrystallize Wormhole

- **Goal:** Achieve exact `2.0/2` mechanism recovery with `0.0` false edits and `0.000` late anchor drift across 100% of seeds in Track 1C (`benchmark_synthetic_itsa.py`), while preserving `0.0%` stationary-null FWER.
- **Resolution (`benchmark_wormhole_fluid_crystallizer.py`, `WORMHOLE_FLUID_LAWS_REPORT.md`):** Auditing the two trapped seeds (304 & 305) showed an entrenched wrong-basis $PH_0$ trap (`{split_0_if_4, xor_4_of_0_5, ...}` absorbing `split_0_if_4_5`). Adding a Law 1 + Law 2 periodic **Shatter-and-Recrystallize Wormhole** (`FluidWormholeITSA`) on accumulated history escaped both traps cleanly: **`rec = 2.00/2` (`5/5` seeds)**, **`false_edits = 0.00`**, **`late_anchor_drift = 0.0000`**, causal $R^2$ rose `0.8754 → 0.8888`, and **`100-null FWER = 0.0%`**.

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

## Wall 5 (Partially Resolved via Law 2 — 2026-12-29): Zero-Val-Peeking Warp Accounting vs. Tight Correlated Bounds

- **Goal:** Avoid the conservative $\log_2 M_t$ union-bound pricing wall while preserving exact finite-sample anytime FWER $\le \alpha$.
- **Progress (`WormholeFluidAndRoleTheory.lean` Theorems 6–9 & `verify_law2_warp_accounting.py`):** Proved and verified **Law 2 (Zero-Val-Peeking Warp Kraft Accounting)**: running the entire $M_{\text{train}}$-candidate search strictly on `train` and submitting only $K_{\text{out}} = 1$ crystallized endpoint to unwarped `val` makes the Kraft surcharge $\log_2(2 K_{\text{out}} / (\alpha_{\text{warp}} u_k))$ independent of $M_{\text{train}}$. On `d = 200 × 8` warps, this preserved **`0.0%` 200-null FWER** (vs `36.0%` for unguarded fixed-gate warps) while lifting weak rare-barrier recovery **`2.88×`** (`26.0% → 75.0%`) over val-peeking Kraft!
- **Remaining frontier:** Tight correlated covering-number / Reusable-Holdout bounds when multiple competing endpoints *must* be compared directly on `val` (e.g., very small $N_{\text{tr}}$ where internal train-CV splits are too noisy).

---

## Wall 6 (Unsolved Generalization of Problem 2): Non-Isotropic & Singular (Watanabe RLCT) Fluid-vs-Crystal Crossover

- **Goal:** Extend the exact closed-form Fluid-vs-Crystal phase boundary $\frac{d}{2}\log_2(1 + S/d) - \frac{s}{2}\log_2(1 + S/s) = \log_2\binom{d}{s} - b_{\text{sw}}$ from isotropic regular linear shifts to **strongly correlated covariates and singular nonlinear models** (neural nets, multi-state Boltzmann mixtures, low-rank factorizations $UV^\top$).
- **Where I stopped:** In the isotropic Gaussian/Laplace regime, the exact closed-form crossover is solved and verified (`96.7%` = `29/30` Monte Carlo phase agreement in [`verify_fluid_crystal_phase.py`](verify_fluid_crystal_phase.py), plus 9 Lean 4 theorems in [`PingPongAndFluidCrystal.lean`](proofs/PingPongAndFluidCrystal.lean)). Beyond regular isotropic shifts, the Fisher matrix becomes ill-conditioned or singular, so $\frac{s}{2}\log_2 m$ overcounts flat parameter directions (as already proved in `crude_bic_overcounts_flat_directions` in `MetaLearningTheory.lean`).
- **Clues toward a solution:** For correlated regular models with empirical covariance eigenvalues $\{\lambda_j\}$, the Fluid log-det generalizes immediately to $\frac{1}{2}\sum_{j=1}^d \log_2(1 + \tau^2 \lambda_j / \sigma^2)$ (effective dimension $d_{\text{eff}}(\tau)$). For singular nonlinear models, Watanabe (2009) showed asymptotic free energy replaces $s/2$ with the **Real Log Canonical Threshold $\lambda_{\text{RLCT}} \le s/2$**.
- **Likely unlock:** Estimate $\lambda_{\text{RLCT}}$ (e.g., via WBIC or local Laplace/sMCMC curvature) for structured biophysical operator classes and test whether plugging $\lambda_{\text{RLCT}}$ into $\Delta_{\text{vol}}$ accurately predicts the Fluid-vs-Crystal phase boundary on nonlinear neural and 3-state Boltzmann shifts.
