# Strong-Model Frontier Handoff v0.5 (`STRONG_MODEL_HANDOFF_V05.md`)

In RSGL v0.5 (`rsgl-v05-theory-and-real-graphs`), we resolved three deeper theoretical walls (`V4_M3` Variance-Component EB for random-sign ultra-weak signals, `V4_M4a` Nonlinear Newton-IFT equilibrium adjoints, `V4_M1` template-free universal matrix-contraction discovery up to 4-body square holonomy), deployed RSGL onto TWO real published scientific graph benchmarks (Rocklin MegaScale 3D protein contact graphs + ISCAS-85 digital logic circuit DAGs), and reached **107 machine-checked Lean 4.16.0 theorems**.

Below are the **three honest deep frontier walls (`V5_M1..V5_M3`)** exposed by our v0.5 real-world & theory experiments:

---

## 1. `V5_M1_DEEP_BOOLEAN_RECONVERGENT_DAG` (Real-World Negative/Partial Result on ISCAS-85 `c6288`!)
- **Observed Evidence:** On real ISCAS-85 digital logic circuits transferring zero-shot from `c432/c499/c880` (`196–443` nodes, depth ≤ 17) to `c3540` (`1,719` nodes) and the 16×16 multiplier `c6288` (`2,448` nodes, depth `124`):
  - RSGL v0.5's contractive Nonlinear IFT equilibrium improved MAE (`0.4005 → 0.3831`) vs 1-hop graph, **but slightly trailed 1-hop graph on $R^2$ (`0.2263` vs `0.2359`) and Spearman $\rho$ (`0.5510` vs `0.5700`)**.
- **Root Cause:** Continuous contractive `tanh(0.75 M h + drive)` saturates around depth ~10, failing to capture exact depth-124 discrete Boolean reconvergent-fanout correlations on a multiplier.
- **Attack Surface:** Couple RSGL's symbolic Boolean-automaton synthesizer (`M1b`) with exact discrete probability / belief-propagation message passing on directed logic DAGs rather than continuous contractive diffusion.

## 2. `V5_M2_PROTEIN_ATOMIC_AND_EVOLUTIONARY_CEILING` (Real-World Ceiling on MegaScale Proteins!)
- **Observed Evidence:** On 51 strictly homology-cluster-disjoint unseen MegaScale proteins (`~50k` single mutations), RSGL v0.5 delivered clean monotonic gains over both sequence-only and 1-hop contact graphs:
  - Site vulnerability: `ρ: 0.458 → 0.623 → 0.638 → 0.654`, `R²: 0.191 → 0.350 → 0.405 → 0.412`
  - Mutation $\Delta\Delta G$: `ρ: 0.441 → 0.533 → 0.554 → 0.567`, `MAE: 0.683 → 0.643 → 0.600 → 0.593 kcal/mol`, `R²: 0.183 → 0.282 → 0.354 → 0.370`
- **Root Cause:** Pure coarse $C_\beta$ contact graphs + 8 textbook AA scalars lack all-atom side-chain rotamer packing geometry (steric clashes, hydrogen-bond angles, electrostatics) and evolutionary conservation context.
- **Attack Surface:** Extend RSGL's typed `EdgeFlow` substrate to **SE(3)-equivariant all-atom geometric vector/angle edges** (`r_ij`, backbone dihedrals `phi/psi`, H-bond orientation tensors) so RSGL can discover true 3D physical energy terms directly on atomic graphs.

## 3. `V5_M3_ULTRA_WEAK_035X_FLOOR_AND_GRAMMAR_FREE_SYNTHESIS`
- **Observed Evidence:** Variance-Component EB crushed `0.6x` SNR (`±0.165`) from `0% → 100%` on `RandomSign_ZeroMean_CEx` at `0%` R5 FWER, while `0.35x` SNR (`±0.095`) honestly hit `0%` both (`40%` any) — matching the finite-sample detection floor for `M = 8, n = 600`. Meanwhile, universal matrix-contraction discovery recovered 3-cycle, 4-cycle square holonomy, and 2-hop curvature (`100%`, `0%` null FP) inside a 20-term walk-4 matrix algebra.
- **Attack Surface:** Open-ended program synthesis of arbitrary equivariant graph tensor contractions (e.g., spectral/non-polynomial invariants and non-Abelian gauge operators) beyond fixed walk length 4.
