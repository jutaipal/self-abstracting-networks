# Open Walls & Honest Boundaries — Bidirectional Neural Residual Self-Abstraction

Following `AGENTS.md`, every wall, partial failure, and honest boundary observed during active falsification is preserved below with all five required fields (**Goal**, **Where I stopped**, **Clues toward a solution**, **Likely unlock**, **Smallest discriminating experiment**).

---

## Wall 1 — Fluid-Shielded Multi-Term Surrogate Lock-In (`DEFERRED`)

- **Goal:** Achieve 5/5-seed exact symbolic recovery and `< 0.35` OOD RMSE on coupled nonlinear regimes (`R5_coupled_mult_synergy`, `R8_regime_sign_shift_ood`) even when Round 1 initially selects a high-correlation ID surrogate (`sin_prod_0_1` for `pair_prod_0_1 + sin(pair_prod_0_1)`, or `cos_diff_0_1` for `abs_diff_0_1`).
- **Where I stopped:** On `R5`, `Bidirectional_HASA` achieves `0.227 / 0.288` (seed 42) and `0.216 / 0.252` (seed 43) ID/OOD RMSE—discovering exact `eki_product_0_1_2` and `compose_sin(pair_prod_0_1)`—but seeds 44 and 45 remain locked at `['sin_prod_0_1', 'linear_5']` (`5.22` and `5.81` OOD RMSE). Similarly on `R8`, 4/5 seeds achieve `0.225–0.320` OOD RMSE while seed 46 remains locked at `['cos_diff_0_1', 'linear_2', 'linear_5']` (`1.292` OOD RMSE).
- **Clues toward a solution:** Adding 1-for-1 support-matched swaps (`_eval_trial` swap branch) helped clean up single-term surrogates, but failed on `R5` seeds 44–45 because on ID $\mathcal{N}(0, 1)$, `sin(x_0)sin(x_1)` simultaneously approximates *both* `1.8 x_0 x_1` and `1.1 sin(x_0 x_1)`, AND Fluid smoothly absorbs the residual `15%` ID discrepancy. Replacing `sin_prod_0_1` with `pair_prod_0_1` alone (1-for-1) therefore looks neutral on ID `val_confirm` until the *pair* `{pair_prod_0_1, compose_sin(pair_prod_0_1)}` is swapped in jointly (2-for-1), or until an active boundary probe evaluates `|x_0|, |x_1| > 2` where `sin_prod` and `pair_prod` diverge sharply.
- **Likely unlock:** (1) Support-clustered **2-for-1 beam replacement** in Crystal confirmation (testing replacing a periodic surrogate $\tilde{\phi}$ with a polynomial base + periodic composition `{base, sin(base)}`), and/or (2) active interventional / high-leverage boundary probing (connecting to H-ASA `pioneer_frontier`) to distinguish ID-equivalent surrogates.
- **Smallest discriminating experiment:** Run a 5-seed `R5` & `R8` test comparing current 1-for-1 swap vs. a 2-for-1 beam swap on `sin_prod` / `cos_diff` active features (strictly accounting for the extra beam candidates in `kraft_selection_bits` on untouched `val_confirm`), checking whether seeds 44–45 on `R5` and seed 46 on `R8` drop from `5.2–5.8 / 1.29` OOD RMSE down to `< 0.35` without raising `R1_pure_null` false discoveries above 0%.

---

## Wall 2 — Epoch-Splitting Tax on Purely Dense Non-Abstractable Functions (`HONEST BOUNDARY`)

- **Goal:** Match end-to-end `Neural_Only` within $\le 2\%$ ID and OOD RMSE even when the true data-generating process contains zero sparse symbolic mechanisms (`R7_pure_dense_nonabstract`: smooth 2-layer tanh+sin dense network over 10 inputs).
- **Where I stopped:** On `R7_pure_dense_nonabstract`, `Bidirectional_HASA` avoids symbolic collapse (`Symbolic_Only` `0.928 / 1.163`) and beats `Residual_Stacking` (`0.631` OOD) and `Abl_NoRebalance` (`0.628` OOD) with `0.404` ID / `0.587` OOD RMSE and matched `1.6%` OOD catastrophic rate—but trails matched-budget `Neural_Only` (`0.352` ID / `0.542` OOD) by `+14.8%` ID and `+8.3%` OOD.
- **Clues toward a solution:** Two factors drive this gap: (1) splitting the fixed 360-epoch budget into 3 fresh-init 120-epoch Fluid restarts prevents Fluid from reaching the same low-loss basin as one continuous 360-epoch pass, and (2) Crystal greedily extracts ~3 linear/1D projections of the dense function (`IC_var = 0.53`), splitting optimization across two separate estimators when a single joint neural representation is statistically tighter.
- **Likely unlock:** Warm-starting Fluid weights across rounds (with a proximal step toward the previous Fluid state after Crystal subtraction) plus an early `StrategicMetaAuditor` check that routes straight to longer-horizon Fluid training when Round-1 Crystal explains `< 30%` of variance and Fluid Hessian rank stays high.
- **Smallest discriminating experiment:** On `R7` (5 seeds), compare fresh-init 3×120-epoch Fluid vs. warm-started 120+120+120-epoch Fluid (resetting only output head & zero-init injection columns for newly added Crystal features) at matched 360 total epochs; success criterion is closing the `R7` OOD gap from `+8.3%` to `< +2%` without losing the `R4` 5/5 XOR3 recovery.

---

## Wall 3 — Wide Unfiltered Injection Overhead When Kraft Firewall Is Bypassed (`DEMONSTRATED BOUNDARY`)

- **Goal:** Achieve near-zero degradation (`< 5%` RMSE tax) even if $p = 24$ completely irrelevant / shuffled features are injected directly into Fluid without Kraft–MDL pre-filtering.
- **Where I stopped:** In `run_targeted_diagnostics.py` (24 shuffled decoy channels bypassing Crystal), `wide_uncalibrated` degrades OOD RMSE **5.8×** (`0.233 -> 1.362`, `||W_inj||_F = 4.73`), and even zero-initialized `calibrated_gated` degrades OOD RMSE **3.9×** (`0.233 -> 0.909`, `||W_inj||_F = 1.87`), because $3 \times 24 \times 64 = 4,608$ injection weights still overfit $N_{\text{tr}} = 400$ rows before early stopping triggers. In full `Bidirectional_HASA`, Kraft–MDL Crystal acts as an effective **Law-3 firewall** (passing `0` noise channels on `R1_pure_null` and only `2–6` confirmed features on signal regimes).
- **Clues toward a solution:** Prior `feature_injection_overhead` Law 3 proved that the wiring tax scales with $p_{\text{cal}} \cdot m$. When $p_{\text{cal}} = 1$ (a single calibrated scalar projection $u = \beta^\top \tilde{\Phi}_C$ before modulating hidden units, or rank-1 bottleneck $A B^\top$ with L1 group sparsity), the injection degrees of freedom drop from $O(k \cdot m)$ to $O(k + m)$.
- **Likely unlock:** Replace full $(k \times m)$ `phi_add`/`phi_mul`/`phi_skip` matrices with a **low-rank bottleneck ($r \in \{1, 2\}$) + group-L1 proximal shrinkage** whenever $k > 6$.
- **Smallest discriminating experiment:** Re-run `run_law3_decoy_injection_test()` with a rank-1 bottleneck FiLM adapter ($24 \to 1 \to 64$, strong L1 on the $24 \to 1$ vector) vs. current full-rank $(24 \times 64)$ FiLM and verify whether OOD RMSE under 24 decoy channels drops from `0.909` to `< 0.30` while preserving `R5` coupled synergy.
