# Open Walls, Honest Boundaries & Future-Model Handoff (`functional-hypersphere-subtraction`)

Following `AGENTS.md` (*Pioneering and communicating to stronger future models*) and `reasoning_helper` F43 (*Capability-Horizon Triage*), every wall below is classified as an **Information/Identifiability Wall** (cannot be broken by stronger models without new data/environments) or a **Capability/Search Wall** (breakable by stronger future models/algorithms on the same locked scoreboard), using the five required handoff fields.

---

## Wall 1 — Same-Environment Reproducible Confounders (`S2a_Confounder_SameEnv`)
- **Classification:** **Information / Identifiability Wall (F43)** — *proven mathematically (Theorem 4) and confirmed empirically.*
- **Goal:** Separate true causal mechanisms $f^*$ from spurious confounders $b$ using only models trained on independent samples from the *same* joint training distribution.
- **Where I stopped:** On `S2a_Confounder_SameEnv`, all 4 independent replicas learn the spurious confounder $x_2 \approx 0.85 f^* + 0.35\nu$ reproducibly, so $\langle g_1, g_2 \rangle > 0$ includes the confounder energy and FHS faithfully retains $x_2$ (OOD RMSE ~1.78, matching `Ensemble_Disjoint`).
- **Clues toward a solution:** Whenever replicas span **shifted environments** (`S2b_Confounder_CrossEnv`), Cross-Environment operator FHS ($M_{\text{grad}}$ with Theorem 4b anisotropic directional noise ellipsoid) separates positive causal eigenvalues from negative confounder eigenvalues and drops OOD RMSE by >40× to ~0.03 with `F1 = 1.00`.
- **Likely unlock:** Interventional probes or multi-environment training splits (no purely passive same-environment algorithm can break observational equivalence).
- **Smallest discriminating experiment:** Already locked in `regimes.py`: `S2a_Confounder_SameEnv` vs. `S2b_Confounder_CrossEnv`.

---

## Wall 2 — Representation-Level Sampling Noise in Single-Model Recovery
- **Classification:** **Partial Information Wall (F43)** for black-box functions; **Capability/Algorithmic Wall** for white-box full-Hessian/influence approximations.
- **Goal:** Subtract the full sampling-noise hypersphere from a **single** trained neural network without independent retraining.
- **Where I stopped:** Last-layer ridge/Gauss–Newton data-split influence (`single_model_influence_pseudo_replicas`) and neuron subnetwork splits (`single_model_subnetwork_pseudo_replicas`) are millisecond-fast and consistently improve single-MLP ID/OOD error slightly, but detect only ~15–25% of the true full-model sampling noise variance (`0.21–0.30` vs. `1.53` in Exp 3) because sampling noise already baked into frozen hidden weights $\phi(x)$ is shared across all readout splits.
- **Clues toward a solution:** Full-network K-FAC / EK-FAC / Arnoldi-Hessian influence approximations or short-horizon LoRA/last-$k$-layer split-data fine-tuning perturb earlier hidden layers without full retraining from scratch.
- **Likely unlock:** Fast low-rank full-network Gauss–Newton / K-FAC leave-half-out influence steps that perturb intermediate representation layers $\phi(x)$ as well as readout weights.
- **Smallest discriminating experiment:** Compare `single_model_influence_pseudo_replicas` (frozen $\phi$) vs. 2-block K-FAC influence pseudo-replicas vs. true disjoint retraining on `S5_CrossArchitecture` (measuring detected `noise_sq` recovery fraction and OOD RMSE at matched wall time).

---

## Wall 3 — Dense High-Intrinsic-Dimensional Unstructured Targets (`S8_DenseUnstructured`)
- **Classification:** **Bias–Variance / Representation-Class Boundary (F44/F45)**.
- **Goal:** Beat full-data neural ensembling (`Ensemble_FullData`) when the ground-truth function has high intrinsic dimensionality (~14 dense smooth modes in $\mathbb{R}^{16}$) and no compact symbolic law.
- **Where I stopped:** Pure explicit graph reconstruction (`FHS_Graph_Crystal`) underfits `S8_DenseUnstructured` (it extracts the dominant linear/oblique projection, then stops at the Kraft–MDL bar). Adding the gated bidirectional neural residual (`FHS_Graph_BiDir`) recovers cleanly to beat `Ensemble_Disjoint`, but still trails `Ensemble_FullData` (whose 4 bootstrap MLPs each see full $N_{\text{disc}}$).
- **Clues toward a solution:** In `S8`, `FHS_Graph_BiDir` uses a single compact residual MLP (`h=32`). An FHS-denoised *low-rank neural residual* (e.g., training a small denoised residual directly against the Wiener-filtered ensemble target $\hat{r}_{\text{Wiener}}$ across the full discovery split with multi-seed averaging inside the residual) could match `Ensemble_FullData` while still keeping any abstractable low-rank component explicit.
- **Likely unlock:** Anisotropic spectral Wiener distillation inside `BidirectionalFHSResidual` (distilling only the reproducible eigenmodes of the parent ensemble residual rather than raw single-MLP residual).
- **Smallest discriminating experiment:** On `S8_DenseUnstructured`, compare `BidirectionalFHSResidual` trained on raw residual vs. FHS-Wiener-filtered parent residual target against `Ensemble_FullData` at matched FLOPs.

---

## Wall 4 — Rotated High-Order Nested Objects (`S6_NestedIntrinsicDim`) — `SOLVED on fhs-sgl-synthesis`
- **Classification:** **Capability / Search Wall (F43)**.
- **Goal:** Recover exact rotated compositional primitives for a 1D periodic + 2D radial shell + 3D triple product embedded in an unknown orthonormal rotation $Q \in O(20)$ (12 orthogonal noise dimensions).
- **Prior observation (`69fc522`):** `FHS_Graph_Crystal` stopped at `ID RMSE = 1.564` (`OOD = 3.104`, `2.0` nodes) and `Ensemble_Disjoint` hit `ID RMSE = 1.883` (`OOD = 3.557`, `43.8%` Cat) because (a) small-$N$ (`400`/replica) MLPs in $\mathbb{R}^{20}$ had `M_grad` `reproducible_dim = 1` (blind to both the 2D radial and 3D triple terms!), and (b) inside any degenerate 3D eigenspace, `M_grad` eigenvectors are unidentifiable up to $O(3)$.
- **Stage 5 intermediate result (`c3bfbe3`, closed-form Stein + Stiefel CP without VarPro):** Implementing replica-level `fhs_tensor3_cp_subspace` (exact `SO(3)` Givens alignment) + data-level split-half Stein `fhs_stein_data_subspaces` recovered all 3 nested objects on 3/3 seeds (`ID = 0.9752`, `OOD = 1.6909`, `3.00` nodes at `115` FLOPs; `FHS_BiDir` `ID = 0.6979`, `OOD = 1.3112`), leaving a ~0.15 rad finite-$N$ angular gap and a `tanh` vs `sin` 1D approximation gap (target set: `< 0.25` ID RMSE without any neural residual).
- **Stage 7 full resolution (`fhs-sgl-synthesis`, VarPro Riemannian/Stiefel Refinement):** Added `FHSGraph.refine_continuous_subspaces(...)` in `san/fhs/graph.py` (pure NumPy/SciPy Golub–Pereyra Variable Projection with QR Stiefel retraction + reversible `tanh -> sin` periodic upgrade, fit strictly on `(X_disc, y_disc)` and committed ONLY if untouched `(X_cf, y_cf)` NLL improves by `> 6.0` bits, otherwise rolled back identically).
- **Verified observed result (`results/wall4_tensor3_results.json`, 3 seeds A/B, 97.0s):**
  - **`FHS_Crystal_Tensor3CP` (115 FLOPs vs 44,032 Ensemble = 383× faster, ZERO neural residual!):** recovers exact `sin(1.50*u^T x)`, `exp(-0.50*||U_2^T x||^2)`, and `xor3(U_3^T x)` in `3.00` nodes on **3/3 seeds**, dropping **ID RMSE `1.5488 → 0.2476`** (**7.59× win** over `Ensemble_Disjoint = 1.8799`, beating the `< 0.25` target!), **OOD RMSE `3.1026 → 0.3517`** (**10.16× win** over Ensemble `3.5732`), and **OOD Cat% `44.33% → 0.28%`** (**158× reduction**)! Per-seed ID RMSE: `0.1113, 0.4151, 0.2165`.
  - `FHS_BiDir_Tensor3CP` (1,406 FLOPs — neural residual only gates on 1/3 seeds!): `ID = 0.2428`, `OOD = 0.3522`, `OOD Cat = 0.39%`.
  - `IterativeFHSLoop_Tensor3CP` (118 FLOPs): `ID = 0.2775`, `OOD = 0.3979`, `OOD Cat = 0.39%`.
  - `S1_PureNoise` (3/3 seeds): **`0.00` nodes, `0` FLOPs, `0.00%` Cat, `ID/OOD = 0.0225`** across ALL arms!
- **Honest remaining boundary:** On 1 of 3 seeds (`seed=1`, `ID = 0.4151`), L-BFGS-B stops in a slightly suboptimal local basin of `xor3` orientation compared to `seed=0` (`0.1113`), showing that multi-start or analytic Riemannian gradients (instead of finite-difference L-BFGS-B) could tighten worst-seed variance further.


---

## Wall 5 — Raw Hidden-Layer CCA Input-Echo & Linear Meta-FHS Saturation
- **Classification:** **Methodological Pitfall (Resolved for Output/Grad FHS)** + **Capability Wall for Meta-Rule Expressivity**.
- **Goal:** (a) Compare internal hidden representations of heterogeneous networks without input-geometry contamination; (b) learn recursive meta-rules that strictly outperform analytical FHS ranking on unseen tasks.
- **Where I stopped:**
  - (a) On `S1_PureNoise`, raw Split-Probe CCA on hidden layers reports `~0.88–0.90` canonical correlation (even on untrained random networks!) due to shared input-geometry echoes $X_P$, whereas Output/Gradient FHS cleanly report `0.00`.
  - (b) In Exp 4 (`Recursive Meta-FHS`), FHS cleanly subtracts spurious curriculum weights (cutting raw meta-overfitting RMSE by ~43% and passing the permuted null with `0/6` rules), but linear reweighting of scalar descriptors merely recovers the analytical `s2_norm` optimum rather than inventing stronger search operators.
- **Clues toward a solution:** For (a), compare *readout-Jacobian-weighted* hidden functional contributions $\tilde{h}_{r,k}(x) = (\partial g_r / \partial h_{r,k})(x)\, h_{r,k}(x)$ rather than raw unweighted $h_{r,k}(x)$. For (b), apply Recursive Meta-FHS to a **library of invented structural macros and operator templates** (graph-writing rewrite macros, as in `learn-graph-writing-rules`) rather than only linear weights over 6 scalar descriptors.
- **Likely unlock:** Macro-library Meta-FHS across multi-domain task curricula (retaining only macros whose cross-task-subset FHS gain clears the meta-noise shell).
- **Smallest discriminating experiment:** Partition 20 multi-step compositional tasks into 4 disjoint task subsets; run macro-extraction per subset and apply cross-subset FHS to retain only reproducible macros, measuring refit-budget savings on 10 unseen tasks.

---

## Wall 6 — Rare-Mechanism vs. Impulsive-Outlier Indistinguishability (`DNA_MPRA_Compound_Noise`) — `SOLVED on fhs-sgl-synthesis`
- **Classification:** **Statistical-Physics Trade-Off / Capability Wall (F43)** — *exposed empirically on Track 2A (`run_track2_bio_experiment.py`), resolved on `fhs-sgl-synthesis` via `cross_split_consistent_burst_gate`.*
- **Goal:** Simultaneously reject 5% random impulsive PCR/barcode spikes ($\pm 9.0$) **and** recover 2%-frequency rare catastrophic cis-regulatory dimer switches (`M11*M12`, `+3.6`; `M13*M14`, `-3.4`) in 120-bp DNA sequence-to-expression data.
- **Prior observation (`69fc522`, marginal `compound_hetero_t`):** Under `DNA_Gaussian_Assay` (no spikes), `FHS_Adaptive_Crystal` explicitly recovered all 5 epistatic cis-regulatory rules including both 2% rare dimers with `0` decoys. Under `DNA_MPRA_Compound_Noise` (heteroscedastic depth variance + 5% $\pm 9.0$ PCR spikes), marginal `FHS_Adaptive_Crystal` diagnosed `compound_hetero_t` (3/3 signal + 3/3 null), rejected all decoys (`0.0`), achieved `0` FP on the DNA null, and beat fixed Euclidean FHS (`1.325` vs `1.622` OOD) — **yet missed the 2% rare dimers (`RareE5 RMSE = 3.403`)** because marginally a 2% rare high-effect switch looks like a 2% impulsive outlier to a redescending Student-$t$ loss before the dimer feature is discovered.
- **Target set prior to fix:** `RareE5 < 1.0`, `OOD RMSE < 0.70`, `0` Null FP.
- **Resolution (`fhs-sgl-synthesis`):** Implemented `cross_split_consistent_burst_gate` in `san/fhs/noise_primitives.py` (wired into `IterativeFHSLoop` and `fit_crystal_readout_with_primitive`), computing bounded-influence winsorized split-half FHS $t$-products $T_{\text{FHS}}(j, k) = t_A(j, k) \cdot t_B(j, k)$ with marginal-synergy gating strictly inside `(X_disc, r_disc, splits)`. Non-replicating random spikes still redescend under Student-$t$, while cross-split-verified rare bursts stay protected (`w_rob = 1.0`) and are proposed to untouched `X_cf` Kraft–MDL.
- **Verified observed result (`results/wall6_dna_mpra_results.json`, 3 seeds A/B):**
  - `RareE5 RMSE`: `3.3921 → 0.6671` (**5.08× win**; `0.482, 0.798, 0.721`)
  - `OOD RMSE`: `1.3133 → 0.5916` (**2.22× win**; `0.781, 0.430, 0.563`)
  - `OOD Cat% (>1.5)`: `15.13% → 2.93%` (**5.16× reduction**)
  - Recovered BOTH `x_11*x_12` and `x_13*x_14` on **3/3 seeds** (plus 3-TF switch `x_6*x_32` on 2/3 seeds) with **`0.00` decoys** and **`0.00` nodes / `0.00%` Cat** on `DNA_MPRA_Compound_NULL` (3/3 seeds).

---

## Invariants vs. Replaceable Crutches
- **Invariants (Keep Locked):** The exact polarization U-statistic (`fhs_pair_identity`, `fhs_multi_replica`), 2×2 factorial variance decomposition (`fhs_factorial_decomposition`), Theorem 4b anisotropic directional noise ellipsoid, 9-regime decoupled terrain (`regimes.py`), strict confirmation/test isolation, and F45 multi-metric evaluator (`models.py`).
- **Replaceable Crutches (Tear Down Freely When Beaten):** Fixed 16-op symbolic primitive dictionary in `FHSGraph`, greedy 1-node-per-round peeling in `FHSDirector`, heuristic `max_confirm_candidates=6` shortlist, and 6-feature linear meta-policy in `recursive_meta.py`. (Marginal-only Student-$t$ down-weighting has been replaced by `cross_split_consistent_burst_gate` on `fhs-sgl-synthesis`.) **Replacement trigger:** Any end-to-end or program-synthesis graph writer that beats `FHS_Graph_BiDir` on the locked 9-regime `LEADERBOARD.tsv` or breaks Wall 4 (rotated 3D+ subspaces) / raw-sequence DNA discovery (lower OOD/RareE5 RMSE + lower FLOPs + 0 pure-noise FP; see `benchmarks/self_abstracting_graph_language/JOINT_FRONTIER_HANDOFF.md`).
