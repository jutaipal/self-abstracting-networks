# Mission: RSGL v0.5 — Deeper Theory Walls (Option 2 First) + Real Scientific Graph Benchmarks (Option 1 Second)

- **Branch:** `rsgl-v05-theory-and-real-graphs` (branched cleanly from `rsgl-v04-egraph-ift-unified@6af6a3b1`; `main` untouched)
- **Prior 4 Branches Pushed & Verified on `origin`:** `05a05fae`, `5b5b1869`, `460eea98`, `6af6a3b1`
- **Started:** `2027-01-01T03:34:52Z`

## Verbatim User Prompt (Unabbreviated)

```text
push if you think important, work on 2 first, then 1, 4 h autonomously max
```

## Part A — Option 2 First: Deeper Language & Theory Walls (`V4_M3`, `V4_M4a`, `V4_M1`)

1. **`variance_component_eb.py` (`V4_M3_RANDOM_SIGN_EB`):**
   - Implement **Second-Moment Variance-Component Empirical-Bayes Shrinkage** (`w_m ~ N(0, tau^2)` with Laplace Marginal-Likelihood / Effective-DF MDL) and compare directly against `IndepOLS_v03` and `SharedMean_EB_v04` on `RandomSign_ZeroMean_CEx` (`0.6x` SNR, `M=8`), `SharedSign_Correlated` (`0.6x`), `R5_PureNull` (`0%` FWER control), AND an ultra-ultra-weak `0.35x` SNR floor test!
2. **`nonlinear_ift_adjoint.py` (`V4_M4a_NONLINEAR_IFT`):**
   - Implement genuinely **nonlinear implicit equilibrium** `h* = tanh(0.55 * M h* + h_in)` with Newton-Raphson forward solver + **exact $O(1)$-memory Nonlinear IFT Adjoint** `(I - 0.55 M^T diag(1 - (h*)^2)) g* = g_out`, verified `< 1e-10` against central finite differences, tested on `NL1_PreNonlinearEq_Cycle`, `NL2_PreNonlinearEq_DualS1_S3`, and `NL3_NonlinearEq_Null`.
3. **`template_free_discovery.py` (`V4_M1_TEMPLATE_FREE`):**
   - Remove hand-crafted triangle/degree stencils; generate a universal matrix-contraction tensor dictionary over `(A, F, x, 1)` up to walk length 4 (`24` algebraic invariants) and test autonomous discovery of:
     - Hidden 3-cycle Hodge curl (`diag(A F A)`)
     - Hidden **4-cycle square holonomy** (`diag(A F A F)` — a brand-new 4-body primitive NEVER in v0.1–v0.4!)
     - Hidden 2-hop non-local graph curvature (`(A^2) x - deg*(A x)`)
     - Pure-noise null control (`0%` false primitive discovery!).

## Part B — Option 1 Second: Real Scientific Graph Deployment (`V4_M4b`)

4. **`real_scientific_graphs.py`:**
   - Deploy RSGL v0.5 (E-Graph AC optimization + interior witness-localized adaptable injection + autodiff/IFT + strict zero-regret `val_confirm` MDL gate) onto **real published scientific graph datasets** (strictly raw data, strictly homology/cluster-disjoint splits, zero external prediction leakage!):
     - **Real Domain 1 — Real Protein 3D Residue Contact Graphs** from raw published Rocklin MegaScale PDBs & ΔΔG experimental measurements (strict protein-disjoint zero-shot splits! Testing whether witness-localized interior graph feature injection + reversible adaptation improves zero-shot stability prediction over a flat base graph model, and reporting honest gains AND honest remaining walls!).
     - **Real Domain 2 — Real Molecular Graphs (`QM9` / `chem_data`) or Real Circuit DAGs (`iscas85_data`)**: Testing RSGL E-Graph compression + interior witness-localized injection on a second distinct real-world graph family!

## Part C — Lean 4.16.0 Proofs (`107` Total), 5-Seed Benchmarks, 4-Page PDF Report & Clean Commit
