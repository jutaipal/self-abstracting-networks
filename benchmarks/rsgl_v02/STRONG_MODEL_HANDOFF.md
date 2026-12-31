# Strong-Model Frontier Handoff (`STRONG_MODEL_HANDOFF.md`)

This document collects every explicit `# STRONG_MODEL_MARKER` left in `benchmarks/rsgl_v02/` where we reached a genuine mathematical, statistical, or architectural wall that could not be overcome honestly without inflating budgets, cheating with oracle leakage, or hand-coding task-specific solutions.

Every marker below includes its exact code location, measured failure/limitation, Lean 4.16.0 formalization (where proven), reproduction command, and concrete attack surfaces for a stronger future model.

---

## Marker 1 — `M1_PRIMITIVE_INVENTION`
- **Code Location:** `benchmarks/rsgl_v02/rsgl_v02_lang.py` (`UNARY_OP_SIGNATURES`, top module docstring)
- **What Works Today:** RSGL v0.2 statically type-checks programs across 5 graph spaces (`NodeScalar`, `EdgeFlow`, `CycleHolonomy`, `NodeMask`, `RegState2`), verifies discrete Hodge cohomology (`max|curl_cycle(grad_edge(x))| = 0.0`), and learns *when* to invoke memory, active queries, representation shifts, search escalation, or neural residuals on opaque tasks.
- **Exact Wall / Where We Stopped:** The typed operators (`curl_cycle`, `deg_scale`, `two_reg_parity`) remain **SUPPLIED** in `UNARY_OP_SIGNATURES`. The system learns routing, ordering, and bounded macro composition, **not** how to invent a new typed graph operator or state-machine transition rule from raw trajectories.
- **Attack Surface for Stronger Model:**
  1. Distill continuous equivariant neural bottlenecks (e.g., an interior `ShadowInject` MLP on edge/node tuples) into minimal typed AST sketches via symbolic regression + type inference under Two-Part MDL.
  2. Discover finite-state register automata (`k = 2, 3` binary/ternary registers) via SAT/CEGIS or differentiable Gumbel-boolean transition search gated by held-out `val_confirm`.

---

## Marker 2 — `M2_GENERAL_REWRITE_COMPILER`
- **Code Location:** `benchmarks/rsgl_v02/rsgl_v02_lang.py` (`BoundedIterate`)
- **What Works Today:** `BoundedIterate` certifies fixed-point convergence vs. period-2 oscillation (`oscillated_period2 = True` on bipartite flip, `converged = True` on monotone reach) within a finite step bound `max_steps`.
- **Exact Wall / Where We Stopped:** RSGL v0.2 does NOT yet support arbitrary user/learner-defined recursive graph-rewriting rules with general confluence and termination proofs (e.g., Wolfram-style multiway normalization or Knuth-Bendix completion inside nested `LetStage` scopes).
- **Attack Surface for Stronger Model:**
  1. Add an equality-saturation / e-graph rewrite pass over the RSGL v0.2 AST with local confluence checks on critical pairs.
  2. Attach well-founded measure certificates (strictly decreasing node/edge rank or contraction factor `< 1`) exported directly to Lean 4 for machine-checked termination.

---

## Marker 3 — `M3_DELOCALIZED_WITNESS` (Hardest & Most Concrete Counterexample!)
- **Code Location:** `benchmarks/rsgl_v02/interior_injection.py` (`I5_DelocalizedGlobalParity_CEx`, top docstring)
- **Lean 4.16.0 Proof:** `RSGLv02.delocalized_global_parity_evades_local_witness` (`proofs/RSGLv02Theory.lean`, Thm 42 — proven with only `[propext]`, `0 sorry`)
- **Exact Measured Failure (5 Fresh Seeds):**
  - On `I5_DelocalizedGlobalParity_CEx`, two distant landmark vertices `(0, V//2)` couple via global XOR `sign(x[0]) * sign(x[V//2])`, shifting `s1_pre` before `s2_mid = sq(nbr_diff(s1_pre))`.
  - **ALL 5 arms fail (`0%` solved):** `NoInjection` (`R² = -17.88`), `OuterOutputResidual_Only` (`R² = -0.22`), `BlindHardEdit_RandomSite` (`R² = -14.57`), `BlindAdaptableResidual_AllSites` (`R² = -8.57`, `2,088` ops), and `WitnessLocalized_AdaptableInject` (`R² = -13.14`, `0%` solved).
  - Reason: every local 1-hop, triangle-cycle, and spatial-ball marginal of `sign(x[0]) * sign(x[V//2])` is identically zero (`Lean Thm 42`).
- **Reproduction Command:**
  ```bash
  python3 -c "import sys; sys.path.insert(0, 'benchmarks/rsgl_v02'); from interior_injection import run_interior_injection_trial; print(run_interior_injection_trial('I5_DelocalizedGlobalParity_CEx', 'WitnessLocalized_AdaptableInject', 7070))"
  ```
- **Attack Surface for Stronger Model:**
  1. **Active Counterfactual Node-Perturbation Queries:** Perturb single landmark nodes (or sparse binary group-testing masks over vertices) and observe global output sign-flip sensitivity to localize non-local pairwise couplings in $O(\log V)$ active queries instead of $O(V^2)$ blind pair search!
  2. **Spectral / Multi-Hop Graph-Attention Witness:** Compute low-frequency graph Laplacian eigenmode interactions or 2-head global self-attention over residual-weighted nodes to detect long-range couplings before escalating to symbolic pair discovery.

---

## Marker 4 — `M4_WEAK_PAIR_SNR_WALL`
- **Code Location:** `benchmarks/rsgl_v02/v02_upgrades.py` (`run_r4_r5_twostage_pair_trial`, top docstring)
- **What Works Today:** Upgrading v0.1 single-term forward BIC to v0.2 `v02_TwoStagePairReversible` (protected top-12 soft-screen + train-RSS pair ranking + single multiplicity-penalized held-out `val_confirm` MDL gate) lifted `R4_WeakComplementaryPair` recovery from **`40%` → `60%`** both-terms (`60%` → `80%` any-term, `R²`: `+0.079` → `+0.117`) at **`15.3×` fewer validation evaluations** (`30.6` → `2.0`), while preserving **`0%` FWER** on `R5_HeavyNullCompute`!
- **Exact Wall / Where We Stopped:** On `40%` of seeds (`2/5`), one of the two weak terms (`SNR ~ 0.27` with `B = 256` distractors, `n_tr = 600, n_va = 300`) still falls below the held-out pair MDL gate required to guarantee `0%` FWER on `R5`.
- **Attack Surface for Stronger Model:**
  1. Test **Model-X Knockoffs** or **Stability Selection** (subsampled train consensus) to separate weak persistent pairs from transient distractor spikes at controlled FDR.
  2. Test **Multi-Task Hierarchical Pooling** across correlated task families so a weak signal that recurs across $M$ tasks boosts effective SNR by $\sqrt{M}$.

---

## Marker 5 — `M5_MULTI_HOP_NONLINEAR_ADJOINT`
- **Code Location:** `benchmarks/rsgl_v02/interior_injection.py` (`_deconvolve_interior_residual`)
- **What Works Today:** Inverting the linear downstream pooling stage `s3_out = D^-1 A s2_mid` via AST ridge deconvolution `(M^T M + lam I)^-1 M^T (y - s3)` sharpened interior rare-pocket localization by `12.3×` (`r = 0.036 → 0.444`, lifting `I3` held-out `R²` from `-0.300` to `+0.780`, Lean Thm 40). (Note: OOF writing-rule setup overhead was resolved via shared `(task_id, ops)` trace memoization, lowering v0.2 setup work to `33,163 < 33,855` for v0.1!)
- **Exact Wall / Where We Stopped:** `_deconvolve_interior_residual` only deconvolves the *final linear* graph pooling stage (`s3_out → s2_mid`), and relies on finite-sample boundary coordinate refinement for `s1_pre` (`I3` solves `40%` at `R² >= 0.85`, mean `R² = +0.780`). Deep 4–8 layer pipelines with multiple interleaved nonlinearities (`sq`, `abs`, `nbr_max`) cannot be inverted by a single linear ridge solve.
- **Attack Surface for Stronger Model:**
  1. Implement an automatic reverse-mode **AST Adjoint / Gauss-Newton Pullback** through arbitrary typed RSGL v0.2 DAGs (using subgradients for `abs`/`nbr_max` and exact Jacobians for `grad_edge`/`curl_cycle`/`nbr_mean`).
  2. Test multi-stage interior injection where two distinct obstructions occur simultaneously at `s1` and `s3` of a 5-stage graph program.
