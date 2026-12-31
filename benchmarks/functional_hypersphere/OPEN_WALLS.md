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

## Wall 4 — Rotated High-Order Nested Objects (`S6_NestedIntrinsicDim`)
- **Classification:** **Capability / Search Wall (F43)**.
- **Goal:** Recover exact rotated compositional primitives for a 1D periodic + 2D radial shell + 3D triple product embedded in an unknown orthonormal rotation $Q \in O(20)$ (14 orthogonal noise dimensions).
- **Where I stopped:** Cross-replica `M_grad` accurately identifies the 6D rotated active subspace (`F1 ~ 0.90+`), and Layer Cake peeling recovers the dominant 1D periodic/oblique and 2D radial terms (beating `Ensemble_Disjoint`), while `FHS_Graph_BiDir` improves further via the residual MLP. However, recovering the exact *rotated 3D triple product* $(q_3^\top x)(q_4^\top x)(q_5^\top x)$ inside the remaining 3D subspace fails reliably because `M_grad` eigenvectors inside a degenerate 3D eigenspace are only identified up to an arbitrary $O(3)$ rotation!
- **Clues toward a solution:** Inside the 3D active subspace $U_3 \in \mathbb{R}^{d \times 3}$ already isolated by `M_grad`, a rotated triple product $z_1 z_2 z_3$ has a **unique 3rd-order cumulant / Hessian tensor** whose symmetric CP decomposition (`T_{ijk} = E[d^3 g / (dz_i dz_j dz_k)]`, or cross-replica 3rd-order tensor FHS!) identifies the exact canonical axes $(q_3, q_4, q_5)$ up to permutation and sign!
- **Likely unlock:** Cross-replica 3rd-order derivative / cumulant tensor CP-ICA inside low-dimensional ($k \le 6$) subspaces isolated by `M_grad`.
- **Smallest discriminating experiment:** On the 3D residual subspace $U_3$ of `S6_NestedIntrinsicDim`, apply symmetric 3rd-order tensor decomposition (or FastICA on residual gradients) to align $(q_3, q_4, q_5)$ and test whether `FHS_Graph_Crystal` drops ID RMSE from ~1.5 down to <0.25.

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

## Wall 6 — Rare-Mechanism vs. Impulsive-Outlier Indistinguishability (`DNA_MPRA_Compound_Noise`)
- **Classification:** **Statistical-Physics Trade-Off / Capability Wall (F43)** — *exposed empirically on Track 2A (`run_track2_bio_experiment.py`).*
- **Goal:** Simultaneously reject 5% random impulsive PCR/barcode spikes ($\pm 9.0$) **and** recover 2%-frequency rare catastrophic cis-regulatory dimer switches (`M11*M12`, `+3.6`; `M13*M14`, `-3.4`) in 120-bp DNA sequence-to-expression data.
- **Where I stopped:** Under `DNA_Gaussian_Assay` (no spikes), `FHS_Adaptive_Crystal` explicitly recovered all 5 epistatic cis-regulatory rules including both 2% rare dimers (`x_11*x_12`, `I(x_14>0 & x_13>0)`) with `0` decoys and `OOD RMSE = 0.308` on seed 0. Under `DNA_MPRA_Compound_Noise` (heteroscedastic depth variance + 5% $\pm 9.0$ PCR spikes), `FHS_Adaptive_Crystal` correctly diagnosed `compound_hetero_t` (3/3 signal + 3/3 null), rejected all decoys (`0.0`), achieved `0` FP on the DNA null (`0.011` vs `0.254` `MLP_Ens_L2`), and beat fixed Euclidean FHS (`1.325` vs `1.622` OOD) — **yet missed the 2% rare dimers (`RareE5 RMSE = 3.403`)** because marginally a 2% rare high-effect switch looks like a 2% impulsive outlier to a redescending Student-$t$ loss before the dimer feature is discovered.
- **Clues toward a solution:** Random impulsive outliers occur at **uncorrelated input coordinates across independent replicas**, whereas a genuine 2% rare biological dimer repeats with the **same sign at the same input pattern `(M11=1, M12=1)` across disjoint splits** (`autoseed_rare_splithalf`!). Pointwise marginal down-weighting throws away rare-event reproducibility; **cross-replica-conditioned outlier gating** only down-weights a residual spike $r_i$ when its input-space neighborhood / feature pattern does *not* replicate in the complementary split!
- **Likely unlock:** Cross-split consistency-gated IRLS / robust loss (`w_i` redescends ONLY for non-replicating spikes, never for cross-split-replicating localized bursts) paired with higher-order Boolean split-half Autoseed on binary motif features.
- **Smallest discriminating experiment:** On `DNA_MPRA_Compound_Noise` (`run_track2_bio_experiment.py`), compare marginal Student-$t$ IRLS against cross-split-consistency-gated Student-$t$ IRLS on `RareE5 RMSE` and `DNA_MPRA_Compound_NULL` FP rate (target: `RareE5 < 1.0`, `OOD RMSE < 0.70`, `0` Null FP).

---

## Invariants vs. Replaceable Crutches
- **Invariants (Keep Locked):** The exact polarization U-statistic (`fhs_pair_identity`, `fhs_multi_replica`), 2×2 factorial variance decomposition (`fhs_factorial_decomposition`), Theorem 4b anisotropic directional noise ellipsoid, 9-regime decoupled terrain (`regimes.py`), strict confirmation/test isolation, and F45 multi-metric evaluator (`models.py`).
- **Replaceable Crutches (Tear Down Freely When Beaten):** Fixed 16-op symbolic primitive dictionary in `FHSGraph`, greedy 1-node-per-round peeling in `FHSDirector`, heuristic `max_confirm_candidates=6` shortlist, marginal (unconditioned) Student-$t$ down-weighting in `noise_primitives.py`, and 6-feature linear meta-policy in `recursive_meta.py`. **Replacement trigger:** Any end-to-end or program-synthesis graph writer that beats `FHS_Graph_BiDir` on the locked 9-regime `LEADERBOARD.tsv` or breaks Wall 6 on Track 2A `DNA_MPRA_Compound_Noise` (lower OOD/RareE5 RMSE + lower FLOPs + 0 pure-noise FP).
