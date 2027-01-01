# Open Walls & Next Frontiers (`self-abstracting-lang-v7`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation (and mirrored in `ASTRA_HANDOFF_PROMPT.md`).

---

### Wall 1 — Near-Bifurcation Nonlinear PDE Optimization (`OffGrid_GrayScott_34n`) via Exact IFT Adjoint Differentiation
- **What fails:** In `diff_fixpoint_v7.py`, truncated 32-step unrolled Adam with a live Block-JVP spectral-radius barrier cut off-grid FitzHugh–Nagumo NRMSE from `0.0659 → 0.0342` (`-48.1%`) and off-grid weighted coupled PDE NRMSE from `0.2762 → 0.1222` (`-55.8%`) with `0.0%` null FD, yet stalled on `OffGrid_GrayScott_34n` (`0.5543 → 0.5555`).
- **Where it fails:** Strongly nonlinear cubic reaction-diffusion steady states (`u * v^2` at `c = 0.39`) operating close to a saddle-node / contraction boundary (`rho(J) -> 1.0`).
- **Root cause:** Truncated 32-step unrolled backprop accumulates biased gradients when convergence requires >50 steps near `rho(J) ~ 0.96`, and naive Adam steps cross the contraction boundary causing repeated barrier rollbacks.
- **Plausible next test:** Replace truncated unrolled backprop with exact Implicit Function Theorem (IFT) adjoint solves `(I - J_F^T) w = dL/du*` via damped CG / Neumann iterations at the converged fixed point `u*` + Levenberg–Marquardt trust-region steps.
- **Expected payoff:** Recovers arbitrary off-grid near-critical nonlinear PDEs down to the observational noise floor (`<0.05` NRMSE) while maintaining exact spectral-radius certification.

---

### Wall 2 — Stronger Deep-GNN Baselines (4-Layer GIN / GATv2) & Probability Calibration on MoleculeNet Classification
- **What fails:** On BACE (`1,512` mols, 671 Murcko scaffolds), `LangV7_3Way_BernMDL_Hybrid` outperformed the matched 2-layer 12-ch Pure MPNN on AUROC (`0.7636` vs `0.7536`) and Brier (`0.1960` vs `0.2012`), yet had higher cross-split AUROC variance (`±0.044` vs `±0.017`). On BBBP (`2,034` mols, 1,027 Murcko scaffolds), pure 2-term Crystal beat Pure MPNN on AUROC (`0.8408 ± 0.025` vs `0.8332 ± 0.056`) and AUPRC (`0.9323` vs `0.9232`), yet had slightly worse raw Brier score (`0.1213` vs `0.1134`).
- **Where it fails:** Probability calibration under severe class imbalance (`77%` positive in BBBP) and comparison against deeper 4-layer edge-conditioned GNN architectures (GIN / GATv2).
- **Root cause:** Logistic Crystal probabilities were uncalibrated (no post-hoc Platt/temperature scaling on `val_confirm`), and our matched GNN baseline used 2 layers (48 hidden) for GPU speed parity rather than a tuned 4-layer GIN/GATv2.
- **Plausible next test:** Benchmark against tuned 4-layer edge-conditioned GIN/GATv2 across all 5 MoleculeNet datasets (`9,514` molecules) and add `val_confirm` temperature scaling (costing 1 MDL scalar bit) for Bernoulli calibration.
- **Expected payoff:** Establishes where symbolic Crystal + 3-Way MDL maintains orthogonal gains against state-of-the-art deep GNNs and tightens probabilistic calibration.

---

### Wall 3 — Real 3D Macromolecular / Protein-Contact Graphs via `SparseGraphBatch`
- **What fails:** `SparseGraphBatch` is verified at `V = 256` on synthetic 3D folded polymer k-NN contact graphs (`5.0e-7` exact equivalence to dense, `10.13×` memory reduction, `100%` solve, `0.0224` NRMSE, `0.0%` FD), but has not yet been evaluated on real experimental 3D protein structures (e.g., PDB / Rocklin MegaScale C-alpha contact graphs under strict homology-cluster-disjoint splits).
- **Where it fails:** Real protein graphs combine variable chain lengths (`V = 40–300`), sequence-separation edge attributes (`|i - j|`), and 3D spatial distance/orientation channels requiring heterogeneous multi-edge sparse kernels.
- **Root cause:** Current `SparseGraphBatch` handles a single scalar `edge_w` per edge rather than multi-channel edge features `(d_3d, seq_sep, backbone_bond)`.
- **Plausible next test:** Extend `SparseGraphBatch` to multi-channel sparse edge weights and benchmark zero-shot transfer on homology-cluster-disjoint real protein contact graphs.
- **Expected payoff:** Bridges the self-abstracting graph language from small-molecule drug discovery (`V <= 85`) to real macromolecular biophysics (`V = 100–300+`).
