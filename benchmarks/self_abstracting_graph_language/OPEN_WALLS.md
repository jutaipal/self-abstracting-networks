# Open Walls & Honest Boundaries — Self-Abstracting Recursive Graph Language

Following `AGENTS.md`, every wall and boundary discovered during active falsification is logged with all 5 mandatory fields (**Goal**, **Where I stopped**, **Clues toward a solution**, **Likely unlock**, **Smallest discriminating experiment**).

---

## Wall 1 — Cross-Domain Zero-Marginal Multiplicative Dark Valley (`DEFERRED`)

- **Goal:** Solve `U3_unseen_masked_wave_cross` ($y = 2.0 \cdot \text{REACH\_2}(x_0, x_2) \cdot \mathcal{L}(x_1) + \epsilon$ on unseen 7×7 boards) to near the `0.20` noise floor using the promoted `P2_REACH2` and `P1_LAPLACIAN` primitives.
- **Where I stopped:** `HASA_Full_LangAndSearch_1x` achieves `0.810 ± 0.081` RMSE (`LearnedLang_Uniform_1x`: `0.794`, `FixedLang_HighCompute_6x`: `0.755`), failing to synthesize `MUL(P2_REACH2(x0, x2), P1_LAPLACIAN(x1, x1))` within the 256-candidate batch.
- **Clues toward a solution:** Because $\mathcal{L}(x_1)$ is zero-mean and independent of $\text{REACH\_2}(x_0, x_2)$, neither factor alone explains the product cleanly on `train`, and the round-robin cross-product buffer `cross_pool[:24]` truncates before pairing `P2_REACH2(x0, x2)` with the diagonal binding `P1_LAPLACIAN(x1, x1)`.
- **Likely unlock:** Coupling a lightweight GPU **Neural Pioneer / Fluid residual critic** over promoted primitive outputs `Phi_prim = [P_m(X)]` whose mixed Hessian $H_{\phi\phi}$ directly flags the exact non-zero cross-term `MUL(P_a, P_b)` without blind enumeration!
- **Smallest discriminating experiment:** On `U3` (5 seeds), fit a tiny 1-hidden-layer GPU critic on the 18 promoted-primitive base outputs `P_m(x_i, x_j)`, propose the top-5 Hessian pairs `MUL(p_a, p_b)` into Round 2's GPU batch (accounting for them in `kraft_bits`), and verify whether `U3` drops from `0.810` to `< 0.25` without hurting `U5` null FD (`0%`).

---

## Wall 2 — Out-of-Language Alien Domain Vocabulary Tax (`HONEST BOUNDARY`)

- **Goal:** Match `FixedLang_Uniform_1x` (`1.561`) or better on genuinely alien unseen operator families (`U6_unseen_alien_max_spread`: 2-hop `NBR_MAX(NBR_MAX(x0 * x1)) - NBR_MEAN(x0)`).
- **Where I stopped:** `HASA_Full_LangAndSearch_1x` scores `1.626 ± 0.054` vs. `1.561 ± 0.102` for `FixedLang_Uniform_1x` (`+4.2%` tax) because evaluating promoted Laplacian/Reach macros consumes slots from the fixed 256-candidate budget when none of those macros apply.
- **Clues toward a solution:** On `U6`, `98.6%` of candidates are stripped by Graph Hypersphere Subtraction and `max_level_used == 0.0` (promoted primitives contribute 0 confirmed terms!). The diagnostic signal that the promoted library is mismatched is already visible at the end of Round 1 (`0` promoted-primitive hypersphere survivors).
- **Likely unlock:** **Reversible Language Fallback** — if Round 1 yields 0 hypersphere survivors among promoted primitives, temporarily disable promoted macros (falling back to pure Level-0 search + deeper `NBR_MAX`/base expansion) for Rounds 2–4!
- **Smallest discriminating experiment:** On `U6` + `U1`–`U5` (5 seeds), add a Round-1 zero-survivor fallback toggle and verify `U6` closes the `+4.2%` gap while `U1` (`0.200`) and `U2` (`0.252`) remain unaffected.

---

## Wall 3 — Differentiable Trainable Parameters Inside Promoted Graph Primitives (`DEFERRED`)

- **Goal:** Allow promoted `GraphPrimitive`s to carry internal continuous trainable parameters on a leash (e.g., learned diffusion rate $\alpha$, learned gate threshold $\theta$ inside `STEP(u - \theta)`), fitted in parallel on GPU across all $B$ candidate subroutines.
- **Where I stopped:** Current `GraphPrimitive` nodes use fixed internal parameters (`STEP` threshold `0.5`) with trainable continuous parameters only at the Ridge readout head.
- **Clues toward a solution:** Wave-batched CUDA tensors `(B, N_g, V)` are already native PyTorch tensors, so replacing hard `STEP` with a straight-through/steep sigmoid $\sigma(\beta(u - \theta))$ and running 15 batched GPU Adam/Gauss–Newton steps over scalar parameters $\theta \in \mathbb{R}^{B \times p}$ with an MDL quantization tax $\frac{p}{2}\log_2 N$ fits directly into `gpu_executor.py`.
- **Likely unlock:** Batched GPU inner-leash optimization + hypersphere subtraction on the residualized outputs.
- **Smallest discriminating experiment:** Test a shifted-threshold Go reachability task (`STEP(u - 1.5)` requiring $\ge 2$ active neighbors, i.e., bootstrap percolation) comparing fixed `0.5` vs. GPU-leashed scalar threshold $\theta$.
