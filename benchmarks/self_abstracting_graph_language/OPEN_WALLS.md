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

## Wall 3 — Differentiable Trainable Parameters Inside Promoted Graph Primitives (`DEFERRED — Left for Stronger Future Models`)

- **Goal:** Allow promoted `GraphPrimitive`s to carry internal continuous trainable parameters on a leash (e.g., learned diffusion rate $\alpha$, learned gate threshold $\theta$ inside `STEP(u - \theta)`), fitted in parallel on GPU across all $B$ candidate subroutines.
- **Where I stopped:** Current `GraphPrimitive` nodes use fixed internal parameters (`STEP` threshold `0.5`) with trainable continuous parameters only at the readout head. Intentionally deferred to stronger future models (see [`JOINT_FRONTIER_HANDOFF.md`](JOINT_FRONTIER_HANDOFF.md) §3 Future Wall B).
- **Clues toward a solution:** Wave-batched CUDA tensors `(B, N_g, V)` are already native PyTorch tensors, so replacing hard `STEP` with a straight-through/steep sigmoid $\sigma(\beta(u - \theta))$ and running 15 batched GPU Adam/Gauss–Newton steps over scalar parameters $\theta \in \mathbb{R}^{B \times p}$ with an MDL quantization tax $\frac{p}{2}\log_2 N$ fits directly into `gpu_executor.py`.
- **Likely unlock:** Batched GPU inner-leash optimization + hypersphere subtraction on the residualized outputs.
- **Smallest discriminating experiment:** Test a shifted-threshold Go reachability task (`STEP(u - 1.5)` requiring $\ge 2$ active neighbors, i.e., bootstrap percolation) comparing fixed `0.5` vs. GPU-leashed scalar threshold $\theta$.
