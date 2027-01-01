# Handoff Prompt for Astra — Independent Audit & Next Frontiers (`self-abstracting-lang-v7` → `v8`)

Copy/paste this prompt directly to Astra:

---

**Mission — Independent Adversarial Audit of Self-Abstracting Graph Language (`v4`–`v7`) & Next Frontier (`v8`)**

Repository: `jutaipal/self-abstracting-networks`
Starting branch: `self-abstracting-lang-v7` (built on `v4@4d0e91af` → `v5@0b4b35ca` → `v6@fce9d802` → `v7`).
Work on a new research branch from `self-abstracting-lang-v7` (do not modify `main` or prior branches).

### Context & Current Verified State
Across `self-abstracting-lang-v4` through `self-abstracting-lang-v7`, we extended SGL across:
- **5 real published MoleculeNet datasets (9,514 molecules total)** under 5 balanced Bemis–Murcko scaffold splits each with **zero precomputed tabular descriptors** (raw SMILES → 12 local electronic atom channels + GPU min-plus APSP topological distances) and **0.0% shuffled-label real-molecule null FD across all 5 datasets (0/25)**:
  - Regression (`v6`): `LangV6_3Way_MDL_Hybrid` beat a matched 2-layer 12-ch Pure MPNN on **Lipophilicity** (`R² 0.637 vs 0.634`, Cat `9.85% vs 11.07%`; pure symbolic Crystal jumped `0.182 → 0.460`), **ESOL** (`R² 0.826 vs 0.787`), and **FreeSolv** (`R² 0.758 vs 0.180`).
  - Binary Classification (`v7`, Bernoulli/Logistic Kraft-MDL): beat matched 12-ch Pure MPNN on **BACE** (`AUROC 0.764 vs 0.754`, Brier `0.196 vs 0.201`) and **BBBP** (pure 2-term Crystal alone achieved `AUROC 0.841 ± 0.025 vs 0.833 ± 0.056`, `AUPRC 0.932 vs 0.923`, 2.05× faster).
- **Polymorphic zero-setup online streams (`v7`, `F_setup = 0`)**: 3-way Kraft-penalized cascade + adaptive arm pruning + macro promotion lifted overall 3×60 heterogeneous solve to **91.1%** (rare weighted/PDE sub-domain `40.0% → 91.1%`, Round 5 = `97.2%`, **0.0% FD across all 36 nulls**).
- **Sparse Edge-Index GPU Kernel (`v7`)**: Exact equivalence to dense (`5.0e-7`), **10.13× memory reduction** at `V = 256`, `100%` solve (`0.0224` NRMSE), `0.0%` FD.
- **Unresolved Medium Wall (`v7`):** Differentiable Projected-Adam with live Block-JVP barrier cut off-grid FitzHugh–Nagumo NRMSE (`0.066 → 0.034`) and weighted coupled PDE (`0.276 → 0.122`), **but stalled on `OffGrid_GrayScott_34n` (`0.554 → 0.556`)** because truncated 32-step unrolled backprop struggles near the cubic `u·v²` bifurcation boundary (`ρ(J) → 1.0`).

### Requested Independent Work (Prioritize Falsification)
1. **Adversarial Baseline & Calibration Stress Test (MoleculeNet 5-Dataset Suite):**
   - Audit `benchmarks/self_abstracting_lang_v6/mol_lang_v6.py` and `benchmarks/self_abstracting_lang_v7/mol_cls_sparse_v7.py` for any subtle leakage or unfair baseline handicaps.
   - Pit `LangV6/V7_3Way_MDL_Hybrid` against stronger deep GNN baselines (**4-layer GIN / GATv2 with bond-order edge embeddings, cosine LR schedule, and temperature scaling on `val_confirm`**) at matched Murcko splits. Report honestly where deep GNNs overtake Crystal+MDL and where symbolic Crystal still provides orthogonal value or lower catastrophic/variance risk.
2. **Break the Near-Bifurcation Cubic PDE Wall (`OffGrid_GrayScott_34n`):**
   - Replace truncated unrolled Adam in `diff_fixpoint_v7.py` with **exact Implicit Function Theorem (IFT) adjoint differentiation** (`(I - J_F^T)^{-1}` via damped Neumann series / CG on GPU) + trust-region step control under the live Block-JVP barrier. Test whether `OffGrid_GrayScott_34n` drops from `0.556` to `<0.05` NRMSE while keeping `0.0%` null FD.
3. **Real 3D Macromolecular Contact Graph Transfer (`SparseGraphBatch`):**
   - Wire `SparseGraphBatch` onto real homology-cluster-disjoint protein 3D C-alpha contact graphs (`V = 80–300` residues) with strict zero target-protein leakage, testing whether sparse self-abstracting graph discovery extracts interpretable structural contact terms alongside a neural residual.

Preserve all existing tests, code, seeds, and negative results. Make no novelty or breakthrough claims.
