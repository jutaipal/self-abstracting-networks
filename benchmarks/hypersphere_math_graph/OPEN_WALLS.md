# Honest Negative Findings & Remaining Open Frontier Walls (HSS-GraphLang)

This log documents every negative finding, structural failure mode, and honest wall measured in the `hypersphere-math-graph` benchmark suite (`results/hss_roundtrip_results.json`, 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]`).

## 1. Ambient High-Dimensional Collapse Without Graph Factorization (Exp. 6B)
- **Measured Evidence:** At a fixed finite sample budget (`N_train = 1000, N_val = 500`), unstructured ambient-$d$ concentric shells achieve `0.839` IoU (`d=2`), `0.932` (`d=4`), `0.968` (`d=8`), drop sharply to `0.640` at `d=16`, and **collapse completely to `0.000` at `d=32`** (Tier-0 rejects because ambient-`d` gradient initialization cannot separate thin concentric shells at `N = 1000` when `(d+1)` BIC parameters per ball + sparse surface density overwhelm finite samples).
- **Graph-Factored Rescue:** When the same shell lives on a sparse local 2D factor subspace embedded inside `R^32`, graph/subspace localization recovers **`0.883` IoU** (`0.883–0.911` flat across `d = 2..32`).
- **Open Frontier Wall:** Discovering arbitrary *non-axis-aligned* low-dimensional subspaces (rotated linear/nonlinear factor manifolds inside `R^d`) requires combining local graph factorization with spectral/contrastive subspace discovery rather than coordinatewise radial correlation.

## 2. Zero-Noise Discretization Overfitting Without a Finite Resolution Floor (Exp. 2 Diagnostic)
- **Measured Evidence:** In our first diagnostic run at exact `sigma = 0.0`, unconstrained dense `12×12` regression achieved `3.38e-15` RMSE and beat `PURE_DIFFUSION` under raw `log(mse)` BIC (`0%` exact recovery at `sigma = 0.0` vs `100%` at `sigma = 0.05`!), and Bipartite SIR retained a `1e-4` spurious reaction rate (`0%` exact SIR at `sigma = 0.0` vs `100%` at `sigma >= 0.01`).
- **Cause & Resolution:** At `sigma = 0.0`, `log(mse)` diverges toward `-∞` and rewards overparameterized models for fitting `O(dt^2)` RK4 + polynomial-derivative truncation error. Introducing an explicit finite numerical resolution floor `eps_floor^2` (our noise-hypersphere floor) lifted Bipartite SIR to `100%` at `sigma = 0.0` and Diffusion to `80%` (`D` error `0.52%`, `4.0/4.0` spurious edges pruned; 1/5 seeds at `sigma=0` still slightly prefers `DIFFUSION_DECAY` with `alpha ~ 1e-3`).

## 3. Heavy-Noise Cavity Erasure & Grazing-Boundary Ambiguity (Exp. 1B & Exp. 6A)
- **Measured Evidence:** On the concentric shell at extreme noise (`coord_sigma = 0.30` + `7.5%` label flips, where coordinate jitter is ~30% of the inner cavity radius `1.15`), `HASA_HSS_Full` conservatively collapses to 1 positive ball (`IoU = 0.638`, still beating un-gated `NoNoiseBallStop` `0.615` which bloats to `3.4` spurious balls). At moderate noise (`sigma = 0.12`), error rate inside the flagged grazing annulus (`|margin| <= 0.24`) is **`26.3%`** vs **`0.7%`** outside (`38×` separation).
- **Fundamental Limit:** When sensor noise approaches cavity radius ($\sigma \sim r_{\text{cavity}}$), information-theoretically no estimator can resolve the hole without active resampling or higher-SNR measurements.

## 4. Small-N CUDA Launch Tax vs. Large-Batch RTX 3060 Throughput (GPU Scaling)
- **Measured Evidence:** On large batches (`N = 200,000` points × 16-ball nerve graph), RTX 3060 achieves **`25.23×` FP32 (`17.94×` FP64)** speedup over CPU (`max_abs_err_fp64 < 1e-12`). However, for tiny single-candidate Adam refinement loops (`N = 1000`, `1–4` balls), per-step Python CUDA launch overhead makes CPU slightly faster (`105 ms` vs `131 ms` warm), requiring hybrid dispatch (CPU for small-$N$ inner refinement, GPU for large-$N$ / parallel-candidate evaluation).

## 5. Beyond Static Fixed-Topology Graphs & Linear-in-Parameters ODEs
- **Open Frontier Wall:** Our current bidirectional compiler/decompiler handles signed hypersphere nerve graphs, linear-in-rate conservation PDEs (`-D L_w u`), bipartite polynomial mass-action reactions (`SIR`), and Hodge edge fields. Extending to **non-polynomial rational laws** (e.g., Michaelis–Menten $V_{\max} S / (K_m + S)$ with nonlinear inner parameters), **missing true edges** (edge *insertion* as well as pruning), and **dynamic graph-rewiring PDEs** remains open future work.
