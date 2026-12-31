# Mission — Bidirectional Neural Residual Self-Abstraction

## Verbatim Mission Scope

Extend H-ASA (opt-in) so it can retain a predictive neural residual (Fluid) alongside its interpretable symbolic abstractions (Crystal), actively supporting each other via calibrated feature injection, neural-to-symbolic discovery, per-revision rebalancing, complexity reduction tracking, and strict reversibility—compared at matched budgets against neural-only, symbolic-only, residual stacking, and one-way injection across nulls, leakage controls, interaction-only signals, distribution shifts, and real-world data.

## Invariants vs. Crutches (With Replacement Triggers)

### Hard Scientific Invariants (Keep)
1. **Three-way anti-leakage split (`train` / `val_screen` / untouched `val_confirm`):** Model weights fit strictly on `train`; early stopping, neural autograd harvesting, per-feature injection gating, and Kantorovich $\alpha$ rebalancing run strictly on `val_screen`; all Crystal additions, swaps, backward prunes, Fluid retentions, and rollbacks are confirmed strictly on untouched `val_confirm` under anytime telescoping Kraft–MDL.
2. **Opt-in isolation:** Default `SANSession`, `HASAOrchestrator`, and `TabularNeuralPioneerAdviser` behavior must remain bit-for-bit unchanged.
3. **Confounder invariance:** Protected channels (`protected_feature_indices`) must have exact zero influence on both Crystal rules and Fluid outputs/derivatives.
4. **Decoupled terrain (`build_regime_dataset`):** Synthetic generators and Delaney ESOL RDKit extraction (excluding the precomputed ESOL baseline column) live cleanly separated from the solver so stronger future solvers can be dropped directly onto the same 315-run scoreboard.

### Current Crutches & Replacement Triggers (Tear Down When Ready)
1. **Greedy single-feature Crystal confirmation (`_screen_and_confirm_crystal_candidates`):**
   - *Why used today:* Keeps wall time `< 0.2s` per round and keeps Kraft candidate counts small.
   - *Replacement trigger:* Replace with 2-for-1 beam / group-swap search or active OOD boundary probing once `R5` seeds 44–45 (`sin_prod_0_1` lock-in) and `R8` seed 46 (`cos_diff_0_1` lock-in) are targeted (see `OPEN_WALLS.md` Wall 1).
2. **Fresh-init Fluid retraining per round:**
   - *Why used today:* Eliminates stale-weight bias when Crystal changes drastically and guarantees clean complexity accounting.
   - *Replacement trigger:* Replace with warm-started Fluid + elastic/proximal weight continuation when targeting purely dense targets (`R7`, currently `+8%` OOD vs. single-pass `Neural_Only`, `OPEN_WALLS.md` Wall 2).
3. **Full-rank $(k \times m)$ FiLM injection matrices:**
   - *Why used today:* Sufficient when Kraft–MDL restricts $k \le 8$.
   - *Replacement trigger:* Replace with rank-1 / bottleneck FiLM projections ($p_{\text{cal}} = 1$) if Fluid ever ingests wide unverified symbolic dictionaries ($k \gg 10$, `OPEN_WALLS.md` Wall 3).
4. **Fixed tabular MLP Fluid architecture:**
   - *Why used today:* Economical on CPU (`43.9s` for 315 runs) and exact 2nd-order autograd Hessians.
   - *Replacement trigger:* Swap in sequence/graph/protein-embedding neural backbones (e.g., PWM500 CNN/transformer or ESM2/MPNN state potentials) against the same `BidirectionalResidualAbstractor` contract once GPU budget is allocated.
