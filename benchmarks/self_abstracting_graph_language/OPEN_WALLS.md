# Open Walls & Honest Boundaries — Self-Abstracting Recursive Graph Language

Following `AGENTS.md`, every wall and boundary discovered during active falsification is logged with all 5 mandatory fields (**Goal**, **Where I stopped**, **Clues toward a solution**, **Likely unlock**, **Smallest discriminating experiment**).

---

## Wall 1 — Cross-Domain Zero-Marginal Multiplicative Dark Valley (`SOLVED on fhs-sgl-synthesis`, prior `DEFERRED`)

- **Goal:** Solve `U3_unseen_masked_wave_cross` ($y = 2.0 \cdot \text{REACH\_2}(x_0, x_2) \cdot \mathcal{L}(x_1) + \epsilon$ on unseen 7×7 boards) to near the `0.20` noise floor using the promoted `P2_REACH2` and `P1_LAPLACIAN` primitives.
- **Prior observation (`self-abstracting-graph-language` @ `b9e65e5`):** `HASA_Full_LangAndSearch_1x` achieved `0.810 ± 0.081` RMSE (`LearnedLang_Uniform_1x`: `0.794`, `FixedLang_HighCompute_6x`: `0.755`), failing to synthesize `MUL(P2_REACH2(x0, x2), P1_LAPLACIAN(x1, x1))` within the 256-candidate batch.
- **Clues toward a solution:** Because $\mathcal{L}(x_1)$ is zero-mean and independent of $\text{REACH\_2}(x_0, x_2)$, neither factor alone explains the product cleanly on `train`, and the round-robin cross-product buffer `cross_pool[:24]` truncates before pairing `P2_REACH2(x0, x2)` with the diagonal binding `P1_LAPLACIAN(x1, x1)`.
- **Resolution (`fhs-sgl-synthesis`):** Implemented **Exact Graph-Level Split-Half Cross-Replica FHS Bilinear Scoring** (`HASAGraphProgramSolver._propose_fhs_hessian_cross_pairs` with `enable_fhs_hessian_pioneer=True`), scoring all unordered pairs `MUL(P_i, P_j)` across strictly disjoint graph halves via graph-level i.i.d. $T_{\text{FHS}}(i,j) = t_A(i,j) \cdot t_B(i,j)$ (respecting intra-graph correlation F08/F35).
- **Verified observed result (`results/fhs_sgl_joint_results.json`, 3 seeds):** `U3` dropped **3.67×** from `0.7242` RMSE (`9.1%` cat) to **`0.1973` RMSE (`R² = 0.968`, `0.0%` cat)** — hitting the exact `0.20` noise floor on **3/3 seeds (`0.200, 0.200, 0.192`)** with **`0.00` terms and `0` bilinear proposals** on both `U5_pure_noise_null` and `U5_Outlier_Null`!

---

## Wall 2 — Out-of-Language Alien Domain Vocabulary Tax (`SOLVED on fhs-sgl-synthesis`, prior `HONEST BOUNDARY`)

- **Goal:** Match `FixedLang_Uniform_1x` (`1.561`) or better on genuinely alien unseen operator families (`U6_unseen_alien_max_spread`: 2-hop `NBR_MAX(NBR_MAX(x0 * x1)) - NBR_MEAN(x0)`).
- **Prior observation (`self-abstracting-graph-language` @ `b9e65e5`):** `HASA_Full_LangAndSearch_1x` scored `1.626 ± 0.054` vs. `1.561 ± 0.102` for `FixedLang_Uniform_1x` (`+4.2%` tax) because evaluating promoted Laplacian/Reach macros consumed slots from the fixed 256-candidate budget when none of those macros applied.
- **Clues toward a solution:** On `U6`, promoted primitives confirmed `0` terms (`confirm_r2 < 0.25`, `max_level_used == 0.0`).
- **Resolution (`fhs-sgl-synthesis`):** Implemented **Reversible Language Fallback** (`enable_reversible_fallback=True` in `HASAGraphProgramSolver.solve()`): if promoted primitives fail to confirm (`confirm_r2 < 0.25`, 0 promoted terms) either in Round 1 (with 0 bilinear pairs) or after Round 2's bilinear pioneer attempt, promoted macros are reversibly disabled and Level-0 2-hop `NBR_MAX` chains are expanded.
- **Verified observed result (`results/fhs_sgl_joint_results.json`, 3 seeds):** `U6` dropped **8.21×** from `1.6768` RMSE (`42.9%` cat) to **`0.2042` RMSE (`R² = 0.985`, `0.0%` cat)** on **3/3 seeds (`0.203, 0.208, 0.201`)**, while `U1` (`0.199`), `U2` (`0.203`), and `U4` (`0.203`) stayed at or beat the baseline with `0` null FD.

---

## Wall 3 — Differentiable / GPU-Leashed Trainable Parameters Inside Promoted Graph Primitives (`SOLVED on fhs-sgl-synthesis`, prior `DEFERRED`)

- **Goal:** Allow promoted `GraphPrimitive`s to carry internal continuous trainable parameters on a leash (e.g., learned gate threshold $\theta$ inside `STEP(u - \theta)`), fitted in parallel on GPU across all $B$ candidate subroutines with an explicit MDL quantization tax.
- **Prior observation (`self-abstracting-graph-language` @ `b9e65e5`):** Current `GraphPrimitive` nodes froze `STEP` at `0.5` with trainable parameters only at the readout head, scoring `0.7830` RMSE (`26.1%` Cat) on shifted-threshold 2-hop bootstrap percolation (`U7_unseen_bootstrap_percolation`, $\theta^* = 1.5$).
- **Resolution (`fhs-sgl-synthesis`):** Added optional leashed scalar `param: Optional[float]` to `GraphNode` (`graph_lang.py`) with shared recursive `inline_expand` propagation (`with_leashed_param`), explicit continuous-parameter MDL bit accounting (`+5.0` bits + $\frac{1}{2}\log_2 N_{\text{cf}}$), and GPU-parallel coarse-to-fine inner-leash optimization with FWER-adjusted Graph Hypersphere Subtraction (`fit_leashed_step_programs_gpu` in `gpu_executor.py`, enabled via `HASAGraphProgramSolver(enable_leashed_params=True)`).
- **Verified observed result (`results/wall3_leashed_params_results.json`, 3 seeds A/B):**
  - `U7_unseen_bootstrap_percolation`: dropped **3.96×** from `0.7830` RMSE (`26.1%` Cat) to **`0.1977` RMSE (`R² = 0.968`, `0.0%` Cat, `1.00` term: `P1_1[1.00](P1_1[1.00](x0, x2), x2)`)** — hitting the exact `0.20` noise floor on **3/3 seeds (`0.195, 0.200, 0.199`)**!
  - Zero regression on `U1` (`0.1986`), `U3` (`0.1973`), and `U6` (`0.2097`), and **`0.00` terms / `0` leashed proposals** on both `U5_pure_noise_null` and `U5_Outlier_Null` (all 6 null runs).
- **Honest remaining boundary:** Current inner-leash optimization handles 1D shared scalar threshold parameters (`STEP`); multi-parameter continuous vector leashes (e.g., joint diffusion rate $\alpha$ + threshold $\theta$ via batched straight-through Adam/Gauss–Newton) remain open for future models.
