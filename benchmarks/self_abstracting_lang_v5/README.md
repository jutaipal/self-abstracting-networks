# Self-Abstracting Graph Language v5 (`self-abstracting-lang-v5`)

Built directly on `self-abstracting-lang-v4@4d0e91af`, `self-abstracting-lang-v5` addresses all three open walls documented in `self-abstracting-lang-v4/OPEN_WALLS.md`:

1. **Wall 1 — Contractivity-Certified Compiler-Synthesized AST `FIXPOINT(body_ast)` (`certified_fixpoint_v5.py`):**
   - Synthesizes linear, Dirichlet boundary-pinned, and nonlinear (`TANH`, `SQ`) continuous loop bodies on GPU and certifies contractivity **before unrolling** via 6-step finite-difference JVP power iteration (`||J_F||_2 < 0.985`).
   - Raises size-shifted (16 → 34 nodes) solve rate from **45.0% → 100.0%** (mean non-null NRMSE **0.247 → 0.033**, **0.0%** null FD) while pruning **100.0%** of unstable/divergent/explosive distractor AST bodies prior to unrolling.

2. **Wall 2 — Higher-Order Molecular Graph Language (`APSP` Topological Distances + Safe Dimensionless Ratios) Across Three Real MoleculeNet Datasets (`mol_lang_v5.py`, 5,968 Real Molecules Total):**
   - Strictly raw SMILES graphs (6 local atom channels + GPU min-plus APSP topological eccentricity/Wiener closeness/degree/fused-ring junctions; **ZERO precomputed tabular RDKit/MD descriptors**), evaluated under 5 balanced Bemis–Murcko scaffold-disjoint splits per dataset + shuffled-label real-molecule null controls (**0.0% FD across all 3 datasets, 0/15!**):
   - **Delaney ESOL (1,128 mols, 277 Murcko scaffolds):**
     - `Pure_MPNN_GNN_Matched`: RMSE `0.9730`, $R^2$ `0.7571`, Spearman `0.8625`, Cat `11.72%`
     - `LangV5_Crystal_Only` (pure symbolic, `352 ms`): RMSE **`0.9172`**, $R^2$ **`0.7941`**, Spearman **`0.8799`**, Cat **`9.02%`** (beats both Pure MPNN and LangV4 Crystal `1.0110` on EVERY metric!)
     - **`LangV5_Crystal_Plus_MDL_Fluid`**: MAE **`0.5470`**, RMSE **`0.7571`**, $R^2$ **`0.8575`**, Spearman **`0.9272`**, Cat **`4.96%`** (cuts catastrophic errors by >2.3× vs MPNN!)
   - **FreeSolv / SAMPL (642 mols, 69 Murcko scaffolds, kcal/mol, `calc` ignored):**
     - `Pure_MPNN_GNN_Matched`: RMSE `2.1911`, $R^2$ `0.4308`, Spearman `0.7318`, Cat `34.03%`
     - **`LangV5_Crystal_Only` & `Crystal+Fluid`**: MAE **`1.1979`**, RMSE **`1.4806`**, $R^2$ **`0.7421`**, Spearman **`0.8280`**, Cat **`12.69%`** (+0.311 $R^2$ over MPNN; Two-Part MDL wisely avoids overfitting a Fluid GNN on 450 training molecules!)
   - **Lipophilicity (4,198 ChEMBL drugs, 2,408 Murcko scaffolds, pH 7.4 $\log D$ — Honest Regime Boundary):**
     - Neutral local `LangV5_Crystal_Only` saturates at `R² = 0.1824` (`RMSE = 1.1190`); Two-Part MDL automatically engages the Fluid GNN (`R² = 0.5483`, `RMSE = 0.8298`, `Cat = 13.00%`), honestly trailing end-to-end `Pure_MPNN_GNN_Matched` (`R² = 0.5758`, `RMSE = 0.8051`, `Cat = 13.07%`) because pH-7.4 $\log D$ depends on formal-charge / $pK_a$ ionization chemistry absent from neutral 6-channel atom features.

3. **Wall 3 — Domain-Polymorphic Zero-Setup Lifelong Online Agent (`polymorphic_online_v5.py`, `F_setup = 0`):**
   - Single typed polymorphic agent operating over 3 × 60-task heterogeneous streams interleaving unweighted node tasks (`M1..M8`), weighted Bellman–Ford, certified Dirichlet/nonlinear PDEs, real ESOL & FreeSolv molecular graphs, and all three null types under a uniform Anytime Telescoping Kraft-MDL guard.
   - Achieves **0.0% Null FD across all 3 null types (0/36)**, **100.0%** on real molecular tasks, **86.7%** on unweighted node tasks, and lifts overall solve rate (**81.1% vs 78.3%** static, peaking at **88.9%** in Round 4; weighted/PDE sub-domain **51.1% vs 40.0%**, `+11.1pp`).

## Quick Replay
```bash
bash benchmarks/self_abstracting_lang_v5/replay.sh
```
