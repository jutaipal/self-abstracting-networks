# Honest Negative Results, Counterexamples & Open Frontier Walls (`recursive-sgl-meta-learner`)

Every negative result, counterexample, and remaining limitation discovered during our reconciliation of `e27a8c94` and `b9e65e5f`, our 6-regime hypersphere subtraction revisit, and our 5-seed all-in-cost `RSGL` benchmark is recorded honestly below.

---

## 1. Confirmed Negative Results & Counterexamples

1. **Why `b9e65e5f` Had 30/30 Identical Errors (`R6_CleanLinear_b9e65e5f` + Lean Thm 29):**
   - Post-execution uniform scalar soft-thresholding `max(0, |c_b| - τ)^2` is strictly rank-invariant above `τ`. When followed by a held-out `val_confirm` MDL gate on clean linearly separable signals (`R6`), it produces **0.0000 predictive accuracy improvement** (`PostScalar = 0.2001`, `Adaptive = 0.2001`), offering only validation screen-compute reduction (`64 → 16` evals, `3×` faster).
2. **Global Hypersphere Subtraction Kills Rare Signals (`R3`) and Weak Complementary Pairs (`R4`) (Lean Thm 30):**
   - Both `PostScalar_b9e65e5f` and un-protected `PreRaw_Global_Unprot` collapse to **`0%` discovery** on localized rare genuine signals (`R3`, `R² = 0.698` vs `0.928` for `Adaptive_HS_Protected`) and **`0%` discovery** on weak complementary pairs (`R4`, `R² = +0.012` vs `+0.051`). Even `Adaptive_HS_Protected` only recovers both weak terms on `20%` of seeds at SNR `~0.27` under `240` distractors — weak complementary recovery under heavy distractors remains an open statistical wall.
3. **Un-Gated Level-2 Nested Recursion Hurts (`Naive_Nested_L2` — Reproducing `e27a8c94`, Lean Thm 31):**
   - Across 16 opaque unseen tasks × 5 seeds, `Naive_Nested_L2` dropped to **`6.8/16 (42%)`** and **`6,352` all-in work/solve**, strictly worse than `Learned_Order_Only` (`7.8/16`, `49%`, `5,571`/solve) due to branching bloat (`(A + M)^d > A^d`).
4. **Single-Task Counterexample Where Recursion Strictly Loses (`T7_FlatWins_Counterex`, Lean Thm 32):**
   - On a single simple unfamiliar task (`N = 1`), `Flat_Elementary_1x` solves in **`904` work** (`0` setup) vs `RSGL_LearnedMeta_Full`'s all-in **`34,162` work** — **flat search wins by `37.8×`!**
   - Across the full mixed distribution, `RSGL` loses on all-in cost/solve for `N ∈ {1, 4, 8}`, breaks even past `Flat_HighBudget` at `N = 16` (`3,485` vs `5,337`), and beats BOTH `Flat_HighBudget` and `Flat_1x` only for `N ≥ 32` (`2,341` vs `2,694`).
5. **Fixed Neural Baseline Still Beats `RSGL` Specifically on `T6_AlienNonSymbolic` (`100%` vs `70%`):**
   - On `3/10` shifted draws of `T6`, the cheap 5-NN smoothness witness slightly underestimated non-symbolic smoothness, causing `RSGL` to stay on symbolic search (`R² ~ 0.893` mean, `70%` solved) whereas always-neural hit `100%` on `T6` (while failing `0%–10%` on `T1, T2, T4, T5`!).
6. **Writing-Rule Probe Still Over-Selected `order_plus_L2_ungated` on `4/5` Seeds:**
   - Because the tiny 2-task source probe (`T1` variant matching L2!) rewarded an L2 shortcut on training probes, `WritingRuleLearner` picked `order_plus_L2_ungated` on `4/5` seeds and `order_only` on `1/5` seeds — showing that learning writing rules reliably requires a larger held-out *out-of-family* validation set for macro gating (otherwise writing-rule CV overfits source motifs!).

---

## 2. Open Frontier Walls (What Is Still Supplied vs. Truly Invented)

- **Supplied Mechanisms vs. Learned Routing:** `RSGL` learns *when* to invoke memory, active queries, representation shifts, neural residuals, search escalation, or abstention on opaque tasks, and learns operator ordering & macro promotion rules — **but it does NOT invent 2-register state machines, Hodge curl operators, or RBF neural architectures from scratch.** Autonomous invention of genuinely new state/representation primitives remains an open research frontier.
- **Occasional Null Escalation Cost (`T8`):** While `RSGL` achieves **`0` false discoveries across all 80 held-out tasks**, spurious Moran's $I > 0.22$ on random draws occasionally triggers unnecessary search escalation before `val_confirm` cleanly rejects it.
