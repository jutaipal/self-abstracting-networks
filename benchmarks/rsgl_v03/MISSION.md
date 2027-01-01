# Mission: RSGL v0.3 — Attacking All Five Strong-Model Frontier Markers (`M1..M5`)

- **Branch:** `rsgl-v03-adjoints-rewrites-discovery` (branched cleanly from `rsgl-v02-witness-injection@5b5b1869`; `main` untouched)
- **Started:** `2027-01-01T01:23:15Z`

## Verbatim User Prompt (Unabbreviated)

```text
OK, go on, work independently until you need input, max 8 hours
```

## Research Program (Systematically Attacking `M1..M5` with Honest Falsification)

1. **`M2_GENERAL_REWRITE_COMPILER` (`rsgl_v03_rewrite.py`):**
   - Typed AST rewrite compiler with explicit well-founded measure termination checking (`mu(rhs) < mu(lhs)`), automated critical-pair local confluence verification (certifying Newman's Lemma confluence AND rejecting non-confluent / unsound unguarded regular-graph rules!), and measured candidate-deduplication savings on symbolic graph search.
2. **`M5_MULTI_HOP_NONLINEAR_ADJOINT` (`rsgl_v03_adjoint.py`):**
   - Exact reverse-mode AST Vector-Jacobian Product (VJP) pullback through deep 5-stage interleaved nonlinear graph DAGs (`nbr_mean -> tanh(nbr_diff) -> nbr_mean -> sq(nbr_diff) -> nbr_mean`), solving early obstructions at `s1`, mid obstructions at `s3`, and **simultaneous two-site obstructions (`s1` + `s3`)** via iterative reversible `ShadowInject`, with `0%` false injection on pure noise (`D4`).
3. **`M3_DELOCALIZED_WITNESS` (`delocalized_group_testing.py`):**
   - Crack `I5_DelocalizedGlobalParity_CEx` (where ALL local witnesses fail, Lean Thm 42) using **Active Counterfactual Binary Group Testing** in `<= 3 * ceil(log2 V)` perturbation queries (vs. `V*(V-1)/2` blind pairs!), testing:
     - `I5a_UnknownLandmarkXOR`: arbitrary unknown distant landmark pair `(u*, v*)`
     - `I5b_StructuralLandmarkXOR_ShiftedV`: randomly permuted vertices where landmarks are structural (`argmax(deg)`, `argmin(deg)`) — active group testing finds `(u*, v*)`, RSGL abstracts their graph-invariant signature, and generalizes zero-shot to larger unseen test graphs!
     - `I5c_PassiveRegularUnlabeledXOR_CEx`: honest remaining negative result when active queries are forbidden AND graphs are vertex-transitive/regular.
4. **`M1_PRIMITIVE_INVENTION` (`primitive_distillation.py`):**
   - Hold out `curl_cycle` and `deg_scale` completely from the operator alphabet; distill their exact symbolic laws (`F_ij + F_jk + F_ki`, `deg_i * v_i`) from equivariant parametric stencil bottlenecks, verify `InventedOp(grad_edge(x)) == 0`, register into RSGL's typed library, and transfer zero-shot to unseen tasks (with `0%` false invention on pure noise).
   - Hold out `eval_two_register_parity` completely on `T2_ParityMemory_G11`; synthesize the exact 2-register BFS-frontier parity automaton truth table from tiny `V = 8` training graphs and generalize `100%` to larger unseen odd-cycle test graphs (`V = 20..26`) under exact all-in work accounting.
5. **`M4_WEAK_PAIR_SNR_WALL` (`weak_pair_pooling.py`):**
   - Compare single-task stability selection vs. multi-task hierarchical pooling (`M ∈ {1, 2, 4, 8}`) on `R4_WeakComplementaryPair` and `R5_HeavyNullCompute`, mapping the exact `SNR × M` phase transition at `0%` FWER.
6. **Lean 4.16.0 Formalization (`proofs/RSGLv03Theory.lean`):**
   - 7 new machine-checked theorems (`Thms 44–50`, total `93` verified theorems in branch; `0 sorry`, `0 Classical.choice`, `-DwarningAsError=true`).
7. **Honest New Frontier Ledger (`STRONG_MODEL_HANDOFF_V03.md`), 4-Page PDF Report, Full Pytest Suite, & Clean Commit.**
