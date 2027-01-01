# STRONG_MODEL_HANDOFF_V06.md — RSGL v0.6 Frontier Markers & Open Walls

Branch: `rsgl-v06-se3-protein-and-belief-dag` (off `rsgl-v05-theory-and-real-graphs@ffd200b8`).

## Resolved Markers from v0.5
1. **`V5_M1_DEEP_BOOLEAN_DAG` → PARTIALLY CRACKED (c3540 SOLVED, c6288 DIAGNOSED):**
   - Pooled unseen ISCAS-85 (`c3540` + `c6288`): `R² = +0.2304 → +0.6034`, `MAE = 0.4020 → 0.2027`, `Spearman = 0.6126 → 0.8237`.
   - `c3540` (1,719 gates, depth 47, `14.6%` reconvergent): `R² = +0.0885 → +0.8909`!
   - `c6288` (2,448-gate 16×16 multiplier, depth 124, `58.2%` reconvergent): `MAE = 0.3735 → 0.2594` (-30.5%), `R² = +0.1853 → +0.2484`.
2. **`V5_M2_PROTEIN_SE3_ATOMS` → CRACKED:**
   - Strictly cluster-disjoint 51 unseen Rocklin MegaScale proteins (zero ESM/MSA/external predictions):
     - `v0.5 Coarse Cβ`: `ρ = 0.5521 [0.5266, 0.5767]`, `MAE = 0.6003`, `R² = +0.3529`, `WT bias = 0.8090`.
     - `v0.6 SE(3) All-Atom`: `ρ = 0.6227 [0.6021, 0.6466]`, `MAE = 0.5623`, `R² = +0.4205`.
     - **`v0.6 WT-Zero StatePot + Pack`: `ρ = 0.6404 [0.6217, 0.6625]`, `MAE = 0.5513 kcal/mol`, `R² = +0.4399`, `cat > 2.0 = 1.78%`, `WT bias = 0.0000` identically!**
3. **`V5_M3` (`0.35×` SNR Scaling + Non-Polynomial Spectral) → CRACKED:**
   - `0.35×` random-sign SNR (`±0.095`): `VarianceComponent_EB` climbs `0% (M=8) → 40% (M=16) → 60% (M=24) → 80% both / 100% any (M=48)` at `0.0%` null FWER (`IndepOLS` & `SharedMean_EB` stay `0.0%`).
   - Normalized Laplacian spectral invariants (`heat_diag_t3`, `greens_diag`, `fiedler_energy`, `heat+fiedler`): **`100%` exact recovery**, `R² = +0.9995..+0.9999` vs walk-4 polynomial `R² = 0.108..0.148` on Fiedler targets, `0.0%` null FP.

---

## Remaining Concrete Frontier Markers for RSGL v0.7+

### `STRONG_MODEL_MARKER [V6_M1_RECONVERGENT_CORRELATION_DAG]`
- **Exact Quantitative Wall:** On `c6288` (16×16 combinational multiplier, depth 124, `58.2%` reconvergent fanout), analytical independent-input `DAGBeliefPropagate` suffers `2×` higher error on reconvergent nodes (`bp_mae_reconv = 0.1371` vs `bp_mae_nonreconv = 0.0710`, formalized in Lean Thm 65), capping zero-shot `c6288 R²` at `+0.2484` despite `c3540` reaching `+0.8909`.
- **Concrete Next Primitive:** 2nd-order **Pairwise Covariance / Correlation Propagation** (`Cov(u, v)` tracked across shared-ancestor fanout cones within a bounded `k`-hop cutset) or bounded-width **Exact BDD / Junction-Tree Conditioning** on local supergates! Target: push zero-shot `c6288 R² > +0.75` and `MAE < 0.12` without per-circuit retraining.

### `STRONG_MODEL_MARKER [V6_M2_ROTAMER_REPACKING_AND_CROSS_ASSAY]`
- **Exact Quantitative Wall:**
  1. Pure fixed-backbone antisymmetric state potentials `Φ(mut, s) - Φ(wt, s)` drop to `ρ = 0.4718` (`R² = +0.1265`) because wild-type PDB coordinates `s` encode evolutionary relaxation around `wt` (~`+0.81 kcal/mol` mismatch).
  2. Even with `v0.6 WT-Zero StatePot + Pack` (`ρ = 0.6404`), pure geometric graph features lack explicit **mutant side-chain rotamer clash/cavity scoring**, **electrostatic salt-bridge / Coulomb energy**, and **cross-assay zero-shot transfer** onto Domainome 1.0 abundance measurements (Lehner lab, zero Domainome training labels) with residual assay-nuisance factorization.
- **Concrete Next Primitive:** Add an SE(3) rotamer steric-clash/cavity energy primitive + screened electrostatic / polar-desolvation graph contraction + zero-shot Domainome 1.0 transfer benchmark with nuisance-factorized calibration! Target: pure-3D zero-shot MegaScale `ρ > 0.67` (zero ESM/MSA) AND validated cross-assay Domainome transfer.

### `STRONG_MODEL_MARKER [V6_M3_MATRIX_FREE_SPECTRAL_SCALING]`
- **Exact Quantitative Wall:** `generate_spectral_matrix_contractions` uses dense `O(V³)` `np.linalg.eigh` on `L_sym`, which is fast for `V ≤ 200` but infeasible for `V ≥ 10⁴` real networks (citation graphs, large VLSI netlists, multi-domain complexes).
- **Concrete Next Primitive:** Matrix-free **Chebyshev polynomial heat-kernel / Hutchinson stochastic trace** and **Lanczos Fiedler-mode** primitives in `O(K |E|)` with formal error-bound certificates in Lean 4, verified to preserve `0%` null FP on shifted `V = 500..2,000` graphs!
