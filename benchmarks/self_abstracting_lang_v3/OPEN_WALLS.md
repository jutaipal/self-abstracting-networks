# Open Walls (`self-abstracting-lang-v3`)

Preserved in standard 5-field format for independent evaluation and follow-on real-world missions.

---

## Frontier 1 — Non-Local Global Reductions & High-Order Chaotic Interactions (`L10 = 0%`)

- **Goal:** Handle targets combining global graph summaries (`GRAPH_MEAN`, `GRAPH_MAX`) with 3-way oscillating nonlinear products (`cos(5*mean(x0)) + sin(4*x0*x1*x2)`).
- **Where we stopped:** `L10_hard_chaotic_counterex` scored `0%` (`NRMSE = 1.028`) across all symbolic/fixed-point arms as intended (confirming honest non-overfitting when local message passing is insufficient).
- **Clues:** Local neighbor operators have receptive field bounded by depth and lack graph-wide broadcast reductions (`GLOBAL_MEAN`, `GLOBAL_MAX`), while `sin`/`cos` require either periodic primitives or Fluid MLP residual fallback.
- **Likely unlock:** Add `GLOBAL_MEAN` / `GLOBAL_MAX` to Level-0 ops and allow Fluid MLP residual harvesting when symbolic/fixed-point `r2_cf < 0.25`.
- **Smallest discriminating experiment:** Add `GLOBAL_MEAN` + `A5_RETAIN_NEURAL_RESIDUAL` fallback on `L10` and check whether `L10` NRMSE drops below `0.35` without increasing `L9` null FD above `0%`.

---

## Frontier 2 — Eliminating Online Bandit Null Exploration Leakage (`13.3%` in Exp 2 vs. `0.0%` in Exp 1)

- **Goal:** Reduce lifelong online LinUCB null false-discovery rate from `13.3%` (2/15 across 3 stream orderings) to strict `0.0%`.
- **Where we stopped:** Static Exp 1 (`LangV3_Full`), Run 0 of Exp 2, and the non-stationary regime-shift stress test all achieved `0.0%` null FD, and **zero** noise primitives were ever promoted into `LangV3Library`, but exploratory bandit escalations on Runs 1–2 leaked 2/15 null FDs.
- **Clues:** When `base_res` on `M8` had 1 marginal survivor or `r_bb >= 0.18`, `OnlineLinUCBDirector` explored `A4`/`A5` without charging an extra anytime telescoping Kraft multiplicity penalty across online stream length `t`.
- **Likely unlock:** Apply anytime telescoping Kraft-MDL penalty `+ log2(t * (t + 1))` on confirmation acceptance for exploratory actions in `LifelongOnlineLangV3`.
- **Smallest discriminating experiment:** Re-run Exp 2 across the same 3 stream orderings with anytime Kraft confirmation gating and verify `mean_null_fd_rate == 0.0` while preserving Round-5 solve rate `≥ 90%`.

---

## Frontier 3 — Weighted-Edge Graph Algorithms & Coupled Continuous Multi-Register PDEs

- **Goal:** Extend `min_plus_relax` (`FIXPOINT`) and `TWOREG_LOOP` to weighted edges `W_ij > 0` (weighted shortest path / Dijkstra / min-cost flow) and coupled continuous 2-register recurrences (wave equation, reaction-diffusion systems `(u_t, v_t)`).
- **Where we stopped:** Current `min_plus_relax` solves unweighted masked shortest-path distance (`30`-node `0.000` NRMSE), `damped_linear` solves scalar equilibrium PDEs (`36`-node `0.070` NRMSE), and `TWOREG_LOOP` solves binary odd-cycle parity (`27`-node `0.000` NRMSE).
- **Clues:** Replacing `nbr_min + 1.0` with `min_j (d_j + W_ij)` directly generalizes `min_plus_relax` to arbitrary edge-weighted graphs on GPU.
- **Likely unlock:** Add optional edge-weight tensor `W` to `GraphDatasetSplit` and a continuous 2-register damped-coupling primitive `COUPLED_PDE_LOOP`.
- **Smallest discriminating experiment:** Evaluate weighted Bellman–Ford on unseen 30-node random positive-weight graphs shifted from 14-node training graphs against fixed-depth GNN/DAG baselines.

---

## Frontier 4 — Real-World Scientific Graph Transfer (Molecules, Protein Residue Graphs & Regulatory Networks)

- **Goal:** Evaluate `LangV3` on real-world scientific graph benchmarks (molecular solubility/ESOL, protein 3D contact graphs / MegaScale $\Delta\Delta G$, gene regulatory graphs) under strict scaffold / homology-cluster splits.
- **Where we stopped:** All LangV1–V3 experiments are controlled synthetic/algorithmic graph benchmarks designed for exact ground-truth falsification and all-in cost accounting.
- **Clues:** Real scientific graphs combine sparse interpretable physical motifs (e.g., local contact counts, Laplacian burial, rare functional pockets) with dense continuous residuals (requiring seamless `Crystal + Fluid` coexistence and Graph-Swap Null Shadows).
- **Likely unlock:** Plug `LangV3Library` + `LifelongOnlineLangV3` into molecular/residue graph splits as an opt-in feature-language front end paired with Two-Part MDL Fluid residuals.
- **Smallest discriminating experiment:** Compare `LangV3 + Two-Part MDL Fluid` vs. matched-budget GNN/MLP on scaffold-split ESOL molecular graphs.
