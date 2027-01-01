# RSGL v0.6 — SE(3) All-Atom Protein Graphs, DAG Belief Propagation, Spectral Discovery & 114 Lean Theorems

Branch: `rsgl-v06-se3-protein-and-belief-dag` (branched from `rsgl-v05-theory-and-real-graphs@ffd200b8`).

## Scope & Scientific Objectives
RSGL v0.6 directly resolves the three frontier walls left open in `benchmarks/rsgl_v05/STRONG_MODEL_HANDOFF_V05.md`:
1. **`V5_M1_DEEP_BOOLEAN_DAG` (`boolean_belief_dag.py`)**: Replaces depth-saturating contractive IFT with topological **`DAGBeliefPropagate`**, non-saturating **`TropicalMaxDepth`**, and **`ReconvergentFanoutWitness`** on real published ISCAS-85 digital logic netlists (zero-shot transfer from `c432/c499/c880` to 1,719-node `c3540` and 2,448-node depth-124 multiplier `c6288`).
2. **`V5_M2_PROTEIN_SE3_ATOMS` (`se3_protein_graph.py`)**: Upgrades coarse C-beta contact balls on real published Rocklin MegaScale 3D protein structures (strictly homology-cluster-disjoint `129/46/51` proteins; zero ESM/MSA/external predictions) to **SE(3)-Invariant All-Atom Geometric Edges** (directional side-chain Half-Sphere Exposure `HSE_up/down`, Ramachandran `(cos/sin phi, psi)`, backbone `N···O <= 3.5 A` H-bond graph, `4.5 A` heavy-atom tight packing, SE(3)-IFT) plus exact WT-self-mutation-zero (`ddG(WT->WT) == 0`) & antisymmetric state-potential physical symmetry ablations.
3. **`V5_M3` (`spectral_and_scaling.py`)**:
   - Exact `M in {8, 16, 24, 32, 48}` task-pooling scaling curve for Variance-Component EB at ultra-ultra-weak `0.35x` SNR (`+-0.095`) under `0.0%` `R5_PureNull` FWER.
   - Non-polynomial Normalized Laplacian spectral invariants (`heat_diag_t1/t3`, `greens_diag`, `fiedler_energy`) breaking walk-4 polynomial ceilings on shifted larger graphs (`V = 28..38`) with `0.0%` null false discovery.
4. **Formal Verification (`proofs/RSGLv06Theory.lean`)**: 7 new machine-checked Lean 4.16.0 theorems (`Thms 65–71`, reaching **114 total verified theorems** in branch, `0 sorry`, `-DwarningAsError=true`).

## Reproducibility
```bash
bash benchmarks/rsgl_v06/replay_v06.sh
```
See [RSGL_v06_SE3_And_Belief_DAG_Report.pdf](RSGL_v06_SE3_And_Belief_DAG_Report.pdf), [LEADERBOARD_RSGL_V06.tsv](LEADERBOARD_RSGL_V06.tsv), and [STRONG_MODEL_HANDOFF_V06.md](STRONG_MODEL_HANDOFF_V06.md).
