# Recursively Self-Abstracting Graph Language (`RSGL`), All-In Recursion Cost & Causal Hypersphere Subtraction

Branch: `recursive-sgl-meta-learner` (branched from `writer-reader-math-graph-loops@eb4e642d`; `main` untouched)

## Overview
1. **Remote Push & Verification:** Pushed all 8 listed research branches (including `writer-reader-math-graph-loops@eb4e642d`) and verified remote accessibility on `origin`.
2. **Forensic Reconciliation (`RECONCILIATION.md`):** Reconciles Astra's independent SGL pilot (`e27a8c94`) and diagnoses why `b9e65e5f` reported `30/30` identical predictive errors with vs. without hypersphere subtraction (post-execution uniform scalar threshold `max(0, |c_b| - τ)^2` is rank-invariant, Lean Thm 29).
3. **6-Regime Causal Revisit of Hypersphere Subtraction (`hypersphere_revisit.py`, 5 seeds):**
   - **Discovery & Accuracy wins (pre-transform structured noise):** `R1` Pre-Transform F46 (`R²: -0.005 → +0.928`, `5.2×` lower RMSE), `R2` Anisotropic Nuisance (`RMSE: 2.37 → 1.06`, `2.2×` lower).
   - **Rare genuine signal & weak pair protection:** `R3` Rare Pocket (`PostScalar/PreRaw = 0%` vs `Adaptive_HS_Protected = 80%`, `R² = 0.928`); `R4` Weak Complementary Pair (`PostScalar = 0%` wipeout vs `Adaptive` preservation).
   - **Compute efficiency & clean counterexample:** `R5` 512-candidate pure null (`64 → 0.0` validation evals, `0%` FWER); `R6` clean linear (`PostScalar = Adaptive = 0.2001`, confirming zero accuracy gain over `val_confirm`).
4. **All-In Cost `RSGL` Meta-Learner on 16 Unfamiliar Opaque Tasks × 5 Seeds (`rsgl_meta_learner.py`, `benchmark_rsgl_meta.py`):**
   - `RSGL_LearnedMeta_Full`: **`14.8/16 (92%)` solved, `0` false discoveries, `3,495` all-in work/solve** (including `33.9k` setup work for ordering, macro/writing-rule learning, and cheap `<5k` meta-router training).
   - Strictly outperforms `Flat_Elementary_HighBudget` (`7.8/16`, `5,352`/solve), `Naive_Nested_L2` (`6.8/16`, `6,352`/solve — reproducing `e27a8c94`!), `Learned_Order_Only` (`7.8/16`, `5,571`/solve), and `Best_Fixed_Remedy_Neural` (`7.2/16`, `1,305`/solve) in reliability, and beats `Flat` on all-in cost/solve past `N ≈ 10–16` tasks — while honestly losing to `Flat_1x` by `37.8×` on the single-task `T7` counterexample (Lean Thm 32).

### Key Artifacts
- **4-Page Visually Verified PDF Report:** [Recursive_SGL_Meta_Report.pdf](Recursive_SGL_Meta_Report.pdf)
- **Lean 4.16.0 Proofs (8 new theorems; 79 total in branch, `0 sorry`):** [proofs/RecursiveSGLTheory.lean](proofs/RecursiveSGLTheory.lean), [proofs/verification_rsgl.txt](proofs/verification_rsgl.txt)
- **Reconciliation, Supplied-vs-Discovered, Open Walls & Verbatim Prompts:** [RECONCILIATION.md](RECONCILIATION.md), [SUPPLIED_VS_DISCOVERED.md](SUPPLIED_VS_DISCOVERED.md), [OPEN_WALLS.md](OPEN_WALLS.md), [MISSION.md](MISSION.md), [VERBATIM_PROMPTS.md](VERBATIM_PROMPTS.md)
- **Code, Benchmark, Results & Tests:** [hypersphere_revisit.py](hypersphere_revisit.py), [rsgl_meta_learner.py](rsgl_meta_learner.py), [benchmark_rsgl_meta.py](benchmark_rsgl_meta.py), [results/rsgl_meta_results.json](results/rsgl_meta_results.json), [LEADERBOARD_RSGL.tsv](LEADERBOARD_RSGL.tsv), [test_rsgl_meta.py](test_rsgl_meta.py)
- **One-Command Replay:** `bash benchmarks/recursive_sgl_meta/replay.sh`
