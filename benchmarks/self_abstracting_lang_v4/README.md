# Self-Abstracting Graph Language v4 (`self-abstracting-lang-v4`)

Built directly on `self-abstracting-lang-v3@517edc9d`, `self-abstracting-lang-v4` addresses all four remaining open frontiers documented in `self-abstracting-lang-v3/OPEN_WALLS.md`:

1. **Frontier 1 — Global Graph Reductions & Edge-Weighted Ops (`lang_v4.py`):** First-class GPU-batched `GLOBAL_MEAN`, `GLOBAL_MAX`, `GLOBAL_SUM`, and edge-weighted `W_NBR_SUM` with variable-size `node_mask` support.
2. **Frontier 2 — Anytime Telescoping Kraft-MDL Online Bandit (`online_lang_v4.py`):** Adds a strict anytime telescoping union-bound confirmation guard (`+ log2(t(t+1)/alpha)`) to `LifelongOnlineLangV3`, reducing online exploratory null false discoveries from **`13.3%` (`2/15`) down to `0.0%` (`0/15`)** across 3 stream permutations (`F_setup = 0`) while lifting mean solve rate (`81.7% -> 85.0%`, Round 5 = `95.8%`) and preserving ceiling dominance (`22.67` solved at `537.6k` ops).
3. **Frontier 3 — Weighted Bellman–Ford & Continuous 2-Register Coupled PDE Loops (`lang_v4.py`):** First-class GPU `FIXPOINT_WEIGHTED_MINPLUS` (exact `0.000` NRMSE on unseen 32-node positive-weight graphs, $W_{vu} \in [0.5, 4.0]$) and provably contractive continuous 2-register `COUPLED_PDE_LOOP` (`0.035` NRMSE on unseen 34-node graphs where 1-register PDEs fail). Overall Frontiers 1 & 3 solve rate rises from **`20.0% -> 100.0%`** (`0.0%` Null FD, mean non-null NRMSE `0.685 -> 0.029`).
4. **Frontier 4 — Real-World Bemis–Murcko Scaffold-Disjoint ESOL Molecular Graphs (`esol_mol_benchmark.py`):** Evaluates on **1,128 real experimentally measured Delaney ESOL molecules** (277 unique Murcko scaffolds, 5 balanced scaffold-disjoint 70/15/15 splits, **ZERO precomputed tabular descriptors** — raw SMILES graphs with 6 elementary local atom channels + covalent bond-order edges `W` only):
   - `BagOfAtoms_Linear` (no graph edges): MAE `0.8473`, RMSE `1.1030`, $R^2$ `0.7002`, Spearman `0.8342`, Catastrophic ($|e|>1.5$) `16.11%` (`1.0 ms`)
   - `Pure_MPNN_GNN_Matched` (2-layer edge-weighted GNN): MAE `0.8166`, RMSE `1.0270`, $R^2$ `0.7332`, Spearman `0.8441`, Catastrophic `12.06%` (`697.5 ms`)
   - **`LangV4_Crystal_Only`** (pure 5–8 term discovered symbolic graph language): MAE **`0.7768`**, RMSE **`1.0110`**, $R^2$ **`0.7503`**, Spearman **`0.8777`**, Catastrophic `13.64%` (**`58.5 ms`**, 11.9x faster than MPNN)
   - **`LangV4_Crystal_Plus_MDL_Fluid`** (discovered Crystal primitives injected into Two-Part MDL-Gated Fluid MPNN): MAE **`0.7098`**, RMSE **`0.9335`**, $R^2$ **`0.7869`**, Spearman **`0.9039`**, Catastrophic **`11.84%`** (`704.3 ms`)
   - **Real-Molecule Shuffled-Label Null FD Rate:** **`0.0%` (`0/5` seeds)**

## Quick Replay
```bash
bash benchmarks/self_abstracting_lang_v4/replay.sh
```

## Key Artifacts
- Report: `Self_Abstracting_Lang_V4_Report.pdf`
- Results JSON & Leaderboard: `results/lang_v4_benchmark.json`, `results/LEADERBOARD.tsv`
- Figures: `figures/fig1_frontiers_1_2_3.png`, `figures/fig2_esol_real_molecules.png`
- Open Walls: `OPEN_WALLS.md`
