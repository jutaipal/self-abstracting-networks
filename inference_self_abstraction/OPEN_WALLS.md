# Open Walls & Unresolved Frontiers — Inference-Time Self-Abstraction

Following [`AGENTS.md`](../AGENTS.md), every remaining failure, proxy gap, negative finding, and open frontier is recorded explicitly with four fields: **Goal**, **Where I stopped**, **Clues toward a solution**, and **Likely unlock**.

---

## Wall 1 (Resolved — 2026-12-29): Entrenched Wrong-Basis Crutches in Track 1C → Closed via Shatter-and-Recrystallize Wormhole

- **Goal:** Achieve exact `2.0/2` mechanism recovery with `0.0` false edits and `0.000` late anchor drift across 100% of seeds in Track 1C (`benchmark_synthetic_itsa.py`), while preserving `0.0%` stationary-null FWER.
- **Resolution (`benchmark_wormhole_fluid_crystallizer.py`, `WORMHOLE_FLUID_LAWS_REPORT.md`):** Auditing the two trapped seeds (304 & 305) showed an entrenched wrong-basis $PH_0$ trap (`{split_0_if_4, xor_4_of_0_5, ...}` absorbing `split_0_if_4_5`). Adding a Law 1 + Law 2 periodic **Shatter-and-Recrystallize Wormhole** (`FluidWormholeITSA`) on accumulated history escaped both traps cleanly: **`rec = 2.00/2` (`5/5` seeds)**, **`false_edits = 0.00`**, **`late_anchor_drift = 0.0000`**, causal $R^2$ rose `0.8754 → 0.8888`, and **`100-null FWER = 0.0%`**.

---

## Wall 2 (Characterized & Pareto-Resolved — 2026-12-29): Universal Ville E-Process & Exact Shannon-Ville Detectability Floor

- **Goal:** Beat `Continuous_TTT` on real unseen human protein paralogs (`Domainome PF00046` & `PF00096`) and short Mozart/Haydn movements (~50 bars) **while** keeping stationary-null FWER $\le \alpha$ and zero null degradation.
- **Resolution (`proofs/RegimeAndSingularPhaseTheory.lean` Theorems 1–6, `benchmark_wall2_regime_then_sparse.py`, `THEORETICAL_WALLS_2_5_6_REPORT.md`):**
  - Formalized the 3-way online crossover ($K$-Regime Library vs. Sparse Crystal vs. Dense Fluid) and proved exact anytime FWER $< \alpha_{\mathrm{reg}} + \alpha_{\mathrm{sparse}}$ for a **Universal Mixture Ville E-Process** $M_t^{\mathrm{univ}} = \frac{1}{2}M_t^{K\text{-Regime}} + \frac{1}{2}M_t^{\text{causal-TTT}}$ ($\mathbb{E}_{H_0}[M_t^{\mathrm{univ}}] \equiv 1$ for all $t$, zero time union-bound penalty).
  - **Empirical verification:** Closed the `9.0%` 100-null FWER leak in old `ITSA_Hybrid` down to **`1.0%` FWER** ($\le \alpha = 2\%$) and **`0.0000` null degradation** across ALL three real domains (vs. `Continuous_TTT`'s `-0.0095`/`-0.0090` $R^2$ and `+0.0200b` NLL null penalties); **beat `Continuous_TTT` on `rare_RMSE`** on both `PF00046` (`1.307 vs 1.308`) and `PF00096` (`1.435 vs 1.444`), and improved real Mozart/Haydn NLL (`2.7555b -> 2.7506b`, `late = 2.6986b`) at `200×` lower null penalty.
  - **Fundamental boundary established:** On short ~60-bar movements with weak per-bar KL ($\approx 0.049$ bits/bar), Theorem 3 proves that certifying a shift at $\alpha = 0.02$ ($\tau = 5.64$ bits) requires $m_{\mathrm{det}} \approx \tau / D_{\mathrm{KL}} \approx 54\text{--}115$ bars, explaining the remaining `0.023b` gap to unconditional TTT as an irreducible Shannon-Ville null-safety tax.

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

## Wall 5 (Resolved — 2026-12-29): Zero-Val-Peeking Warp Kraft & Correlated Covering-Number Kraft Sharpening

- **Goal:** Avoid the conservative $\log_2 M_t$ union-bound pricing wall while preserving exact finite-sample anytime FWER $\le \alpha$.
- **Resolution (`WormholeFluidAndRoleTheory.lean` Theorems 6–9, `RegimeAndSingularPhaseTheory.lean` Theorems 15–16, `verify_law2_warp_accounting.py`, `benchmark_wall6_spectral_rlct.py`):**
  - **Train-side encapsulation (Law 2):** Running $M_{\mathrm{train}}$-candidate search strictly on `train` and gating only $K_{\mathrm{out}} = 1$ crystallized endpoint on `val` makes the Kraft surcharge independent of $M_{\mathrm{train}}$ (`0.0%` 200-null FWER vs `36.0%` unguarded, `2.88×` higher weak rare-barrier recovery `26.0% -> 75.0%` over val-peeking Kraft; integrated live into `unified-self-abstractor-api@5ca4a56`).
  - **Correlated covering-net sharpening (Wall 5):** When multiple correlated candidates must be evaluated directly on `val`, replacing the naive union bound ($\log_2 M$) with an $\epsilon$-cover net ($\log_2 N_{\mathrm{cov}}$) strictly lowers the Kraft threshold while maintaining exact anytime FWER $< \alpha$: on $M=256$ correlated candidates (`AR(0.94)` $N_{\mathrm{cov}}=86$ and `16 TF motif families` $N_{\mathrm{cov}}=16$, threshold `13.32b -> 9.32b`), 200-null FWER stays `0.5%–1.0%` ($\le 5\%$) while weak-signal power jumps `+8 pp` (`52% -> 60%` and `42% -> 50%`).

---

## Wall 6 (Resolved — 2026-12-29): Non-Isotropic Spectral $d_{\mathrm{eff}}$ & Singular Watanabe RLCT Fluid-vs-Crystal Duality

- **Goal:** Extend the exact closed-form Fluid-vs-Crystal phase boundary from isotropic regular linear shifts to **strongly correlated covariates and singular nonlinear models** (low-rank $UV^\top$, neural nets, 3-state Boltzmann).
- **Resolution (`proofs/RegimeAndSingularPhaseTheory.lean` Theorems 7–14, `benchmark_wall6_spectral_rlct.py`, `THEORETICAL_WALLS_2_5_6_REPORT.md`):**
  - **Exact Opposing-Forces Duality proved in Lean 4:** Algebraic Schur-concavity of $\det(I+\Sigma)$ proves covariate correlation strictly reduces Fluid's log-det complexity ($\frac{1}{2}\sum_j \log_2(1 + \tau^2 \lambda_j/\sigma^2)$) and pulls the phase boundary **toward Fluid**, whereas model singularity ($\lambda_{\mathrm{RLCT}} < s/2$, e.g. low-rank $UV^\top$ $\mathrm{GL}(r)$ gauge) pulls it **toward Crystal**.
  - **Empirical verification (Anisotropic Spectral $d_{\mathrm{eff}}$):** On $d=64$ AR($\rho$) + real human `K562 lentiMPRA` 4-mer enhancers (`real K562 d_eff = 41.4 / 64`), the Wall-6 spectral formula lifts Fluid-vs-Crystal phase agreement from `80.6% -> 91.7%` overall and **`79.2% -> 95.8%` (`23/24`)** across the high-correlation & real-`K562` band.
  - **Empirical verification (Singular Watanabe RLCT):** On $8\times 8$ rank-2 $UV^\top$ at singular true rank $r_0=1$ (naive BIC $s/2 = 16.0$, regular $d_{\mathrm{reg}}/2 = 14.0$, exact Aoyagi-Watanabe $\lambda_{\mathrm{RLCT}} = 11.0$), tempered WBIC ($\beta = 1/\ln n$) recovers **$\hat{\lambda}_{\mathrm{RLCT}} = 11.82$** and doubles Fluid-vs-Crystal phase accuracy from **`44.4%` (`4/9`) → `88.9%` (`8/9`)**.
