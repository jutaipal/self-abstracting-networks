# Mission: RSGL v0.6 — Cracking Real-World Frontier Walls (ISCAS-85 DAG Belief Propagation, SE(3) All-Atom Protein Contact Graphs, Spectral Discovery & 0.35× M-Scaling)

- **Branch:** `rsgl-v06-se3-protein-and-belief-dag` (branched cleanly from `rsgl-v05-theory-and-real-graphs@ffd200b8`; `main` untouched)
- **Started:** `2027-01-01T03:53:42Z`

## Verbatim User Prompt (Unabbreviated)

```text
OK, please give me commit IDs and go on
```

## Objectives (Attacking `V5_M1`, `V5_M2`, `V5_M3`)

1. **`boolean_belief_dag.py` (`V5_M1_DEEP_BOOLEAN_DAG`):**
   - Add exact analytical topological **DAG Signal-Probability Belief Propagation** (`AND/NAND/OR/NOR/XOR/NOT/BUFF`) + **Tropical Max-Plus Arrival Depth** (non-saturating up to depth 124!) + **Reconvergent-Fanout Structural Witness**.
   - Test zero-shot generalization from small ISCAS-85 circuits (`c432/c499/c880`) to unseen `c3540` (1,719 nodes) and `c6288` (2,448-node 16×16 multiplier, depth 124!), and quantify the exact reconvergent-fanout residual gap (Lean Thm 65).
2. **`se3_protein_graph.py` (`V5_M2_PROTEIN_SE3_ATOMS`):**
   - Extend RSGL's typed `EdgeFlow` substrate to **SE(3)-invariant all-atom 3D protein geometry** strictly from raw AlphaFold PDB coordinates (zero external predictions, zero ESM/MSA, strict `129/46/51` zero-cluster-overlap split):
     - Exact backbone dihedrals `(cos phi, sin phi, cos psi, sin psi)`
     - Exact directional side-chain **Half-Sphere Exposure (`HSE_up` vs `HSE_down`)** along `CA→CB`
     - All-atom heavy-atom tight packing (`d <= 4.5 Å`) & backbone hydrogen-bond graph (`N···O <= 3.5 Å`)
     - Exact WT-identity-free mutation difference features guaranteeing `ddG(WT->WT) == 0` identically (Lean Thms 67–70).
3. **`spectral_and_scaling.py` (`V5_M3`):**
   - Map exact `M ∈ {8, 16, 24, 32}` phase transition for ultra-ultra-weak `0.35×` SNR (`±0.095`) under Variance-Component EB at `0%` R5 FWER (Lean Thm 71).
   - Add non-polynomial **Normalized Laplacian Spectral Invariants** (heat-kernel diagonal `exp(-t L)`, Green's resolvent `(I + L)^-1`, Fiedler energy) and test discovery against finite walk-4 polynomial ceilings.
4. **7 New Lean 4.16.0 Theorems (`proofs/RSGLv06Theory.lean`, `Thms 65–71` → `114` Total Verified!).**
