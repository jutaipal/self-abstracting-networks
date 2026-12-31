# Mission: RSGL v0.2 — Typed Graph-Program IR, Witness-Localized Adaptable Feature Injection, OOF Writing Rules & Frontier Markers

- **Branch:** `rsgl-v02-witness-injection` (branched cleanly from `recursive-sgl-meta-learner@05a05fae`; `main` untouched)
- **Started:** `2026-12-31T18:13:59Z`

## Verbatim User Prompt (Unabbreviated)

```text
can you go on to improve the language, and these points, if you get stuck leave marker for stronger model that will come later, work autonomously for 1 hour unless you find something really exciting
```

## Preceding Context Question (Verbatim)

```text
OK if you think so, is the language draft now ready? what are the limitations? what is the utility in self-abstraction at graph level, and in feature injection? do we know where to inject or edit features inside graphs, or inject where the feature will be adapted?
```

## Concrete Scientific & Engineering Objectives

1. **Upgrade RSGL from flat operator chains (v0.1) to a typed Graph-Program IR (`rsgl_v02_lang.py`):**
   - Explicit graph types (`NodeScalar`, `EdgeFlow`, `CycleHolonomy`, `RegisterState`, `GraphMask`, `ShadowResidual`).
   - Structured AST nodes: `OpNode`, `LetBind`, `Pipeline`, `BoundedIterate` (with explicit termination bound & oscillation/fixed-point certificate), and first-class `ShadowInject(site_id, feature_expr, mode, gate, reversible=True)`.
   - Static type-checker, reversible rollback gate, and exact all-in operation cost meter.
2. **Empirically test Witness-Localized Adaptable Interior Feature Injection (`interior_injection.py`):**
   - Compare 5 arms (`NoInjection`, `OuterOutputResidual_Only`, `BlindHardEdit_RandomSite`, `BlindAdaptableResidual_AllSites`, `WitnessLocalized_AdaptableInject`) across 5 interior graph regimes:
     - `I1_PreCollapseCycleH1`: Cycle holonomy obstruction inside Stage 1 before destructive pooling (`abs`/`nbr_mean`) in Stage 2.
     - `I2_PreCollapseSymmetry`: Degree-aliased `sum`-vs-`mean` symmetry collapse inside Stage 1 before nonlinear Stage 2.
     - `I3_PreCollapseRarePocket`: Localized rare genuine pocket in Stage 1 masked by global pooling/thresholding in Stage 2.
     - `I4_PureNoiseInteriorNull`: Pure i.i.d. noise interior residual (tests false-injection rate & reversible rollback).
     - `I5_DelocalizedGlobalParity_Counterex`: Genuine counterexample where two distant subgraphs carry XOR/parity coupling with identical local 1-hop / single-cycle marginals — proving where purely local witnesses FAIL (`STRONG_MODEL_MARKER`).
3. **Fix v0.1 Measured Weaknesses (`v02_upgrades.py`):**
   - **Out-Of-Family (OOF) Stratified CV for `WritingRuleLearner`:** Fix the `4/5`-seed un-gated L2 overfitting observed on small in-family probes.
   - **Multi-Scale Spectral / Permutation-Calibrated Meta-Evidence:** Improve `T6_AlienNonSymbolic` routing (`70%` → higher) and cut wasted `T8` null escalation while preserving `0` false discoveries and zero oracle leakage.
   - **2-Stage Reversible Orthogonal Complementary Pair Screen for `R4`:** Test whether protected 2-stage pair screening improves weak complementary recovery (`R4`) without inflating `R5` null FWER, and calculate the finite-sample SNR floor if a statistical wall remains.
4. **Formalize 6 New Lean 4.16.0 Theorems (`proofs/RSGLv02Theory.lean`):**
   - Post-collapse output injection impossibility, reversible zero-init zero-regret, destructive hard-overwrite signal loss, blind all-site branching inflation, delocalized global parity evading local witnesses, and OOF writing-rule dominance.
5. **Leave Explicit `STRONG_MODEL_MARKER` Handoffs (`STRONG_MODEL_HANDOFF.md` + inline code markers):**
   - Document every genuine wall we hit with exact reproduction commands, measured numbers, Lean obstructions, and concrete next-model attack surfaces.
