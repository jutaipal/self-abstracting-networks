# Functional Hypersphere Subtraction (`functional-hypersphere-subtraction`)

> **Core module:** [`san/fhs/`](../../san/fhs/) (`17/17` unit tests in [`tests/test_fhs.py`](../../tests/test_fhs.py), zero-torch lazy import in `san/__init__.py`)
> **Mathematical foundation & prior-art audit:** [`san/fhs/THEORY.md`](../../san/fhs/THEORY.md)
> **Human-readable 4-page PDF brief (visually verified):** [`Functional_Hypersphere_Subtraction_Report.pdf`](Functional_Hypersphere_Subtraction_Report.pdf)
> **Honest boundaries & 5-field future-model handoff:** [`OPEN_WALLS.md`](OPEN_WALLS.md)

---

## 1. Summary & Answer to the Decisive Question

**Decisive Question:** *Does noise-corrected functional graph reconstruction provide value beyond simply averaging independent models?*

**Empirical Verdict (450 matched-budget runs: 9 locked regimes × 10 arms × 5 seeds, plus 5 diagnostic, closed-loop & adaptive-noise studies):**
- **Yes, decisively on structured, sparse, rare, interaction, collinear, cross-environment, and heterogeneous-architecture problems** — where **Functional Hypersphere Subtraction (FHS)** beats **BOTH** the matched-data 4-replica parent ensemble (`Ensemble_Disjoint`, **8/9 OOD wins**) **AND** the stronger 4×-data bootstrap ensemble (`Ensemble_FullData`, **6/9 OOD wins**), while cutting median inference compute by **2,787×** (`0–27 FLOPs` vs. `27k–44k FLOPs`), cutting OOD catastrophic errors dramatically, and exposing exact human-readable equations with **0.0 pure-noise false discoveries**.
- **Honest Boundaries (No Universal Superiority Claimed):**
  1. **Same-environment reproducible confounders (`S2a`):** Same-distribution FHS cannot distinguish a spurious confounder shared across all training splits from causal signal (Theorem 4 Information Wall; OOD RMSE `1.770` vs. `0.048` when cross-environment replication is available in `S2b`).
  2. **Dense, high-intrinsic-dimensional unstructured functions (`S8`):** Pure symbolic `FHS_Graph_Crystal` underfits (`1.239` OOD). Adding the gated bidirectional neural residual (`FHS_Graph_BiDir`) beats `Ensemble_Disjoint` on ID (`0.881 vs 0.897`) and narrows OOD (`1.157 vs 1.111`), while `Single_MLP_Reg` (`0.849`) and `Ensemble_FullData` (`0.929`) remain ahead on dense targets.
  3. **Single-model recovery without retraining:** Last-layer ridge-influence splits (`SingleModel_FHS`) and subnetwork splits remove readout-level sampling noise, but capture only ~15–25% of full sampling noise variance because representation-level noise is baked into frozen hidden weights (Exp 3).

---

## 2. Main 9-Regime Falsification Table (5 Seeds, Mean Untouched ID / OOD RMSE)

Full per-seed JSON & F45 metrics (including rare-stratum RMSE, catastrophic error %, $q_{99}$, Gaussian NLL bits, 95% coverage, MDL bits, and wall time): [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv) and [`results/fhs_benchmark_results.json`](results/fhs_benchmark_results.json).

| Regime | Single Reg (ID / OOD) | Ens Disj (ID / OOD) | Ens Full (ID / OOD) | Distilled (ID / OOD) | FHS Spectral (ID / OOD) | **FHS Crystal (ID / OOD)** | **FHS BiDir (ID / OOD)** | FHS F1 | Crystal FLOPs | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1_PureNoise` | 0.153 / 0.249 | 0.189 / 0.298 | 0.576 / 0.923 | 0.153 / 0.250 | 0.043 / 0.052 | **0.022 / 0.022** | **0.022 / 0.022** | **1.00** | **0** | Beats BOTH Ens (0.0 FP) |
| `S2a_Confounder_SameEnv` | 0.145 / 0.705 | 0.291 / 1.802 | 0.208 / 0.736 | 0.304 / 1.906 | 0.328 / 1.792 | 0.242 / 1.770 | 0.242 / 1.770 | 0.80 | 9 | **Wall (Thm 4)** |
| `S2b_Confounder_CrossEnv` | 0.128 / 0.270 | 1.169 / 1.623 | 0.168 / 0.300 | 1.033 / 1.460 | 1.175 / 1.670 | **0.037 / 0.048** | **0.037 / 0.048** | **1.00** | **7** | **Beats BOTH Ens (34× OOD)** |
| `S3_RareMasked` | 0.691 / 1.048 | 0.852 / 1.433 | 0.720 / 1.118 | 0.840 / 1.427 | 0.858 / 1.398 | **0.487 / 0.595** | **0.483 / 0.588** | **1.00** | **27** | **Beats BOTH Ens (Rare 3.15→1.97)** |
| `S4_XOR_Complementary` | 0.988 / 2.606 | 1.733 / 3.523 | 1.239 / 2.812 | 1.758 / 3.583 | 2.006 / 3.759 | 1.306 / 3.357 | **0.903 / 2.761** | 0.57 | 9 | **Beats BOTH Ens** |
| `S5_CrossArchitecture` | 0.418 / 1.226 | 1.238 / 2.540 | 0.851 / 1.893 | 1.181 / 2.401 | 1.976 / 3.786 | 0.728 / 1.152 | **0.477 / 0.902** | **1.00** | **12** | **Beats BOTH Ens (2.8× OOD)** |
| `S6_NestedIntrinsicDim` | 1.083 / 2.516 | 1.836 / 3.499 | 1.535 / 3.158 | 1.855 / 3.512 | 1.795 / 3.382 | 1.693 / 3.324 | **1.529 / 3.168** | 0.88 | 23 | Beats Disj Ens (3D rot wall) |
| `S7_CollinearCollective` | 0.262 / 0.879 | 0.558 / 1.507 | 0.294 / 0.934 | 0.547 / 1.527 | 0.701 / 1.548 | **0.034 / 0.049** | **0.034 / 0.049** | **1.00** | **16** | **Beats BOTH Ens (31× OOD)** |
| `S8_DenseUnstructured` | **0.675 / 0.849** | 0.897 / 1.111 | 0.718 / 0.929 | 0.905 / 1.135 | 0.898 / 1.066 | 0.948 / 1.239 | 0.881 / 1.157 | 0.80 | 27 | **Boundary (ID beats Disj)** |

---

## 3. Targeted Diagnostic, Recursive, Closed-Loop & Adaptive-Noise Studies (Exps 2–6)

1. **Exp 2 — Exact Factorial Noise Decomposition & Unequal Sample Sizes:**
   - 4 samples × 3 seeds (12 models): `Total = 4.3058 = Reproducible Signal (3.5256) + Sampling Var (0.5940) + Optimization Var (0.1862)` (exact identity residual = `0.0`).
   - Cross-Environment Confounder audit: cleanly isolates `Causal Invariant Signal = 0.9464` from `Environment Confounder Bias = +0.3760`.
   - Unequal sample sizes (`n = [100, 200, 500, 1000]`): precision-weighted FHS reduces noise energy (`0.493 vs 0.871`) and cuts ensemble RMSE from `0.6325` to `0.3949`.
2. **Exp 3 — Cross-Architecture Input-Echo Pitfall, Collective Reproducibility & Single-Model Audit:**
   - **Input-Echo Pitfall:** Raw hidden-layer Split-Probe CCA yields `0.884` on `S1_PureNoise` and `0.85–0.97` on untrained random networks (echoing shared input geometry $X_P$), whereas Output FHS (`-0.0026`, `above_shell=False`) and Gradient FHS (`0` dims) give exact zero on `S1_PureNoise` and `0.55–0.79` agreement across all 6 heterogeneous architecture pairs on `S5`.
   - **Collective Superadditivity (`S7`):** Sum of individual reproducibilities = `1.8235` vs. collective sum reproducibility = `7.1977` (**3.95× superadditive**).
   - **Single-Model Wall (`S5`):** Subnetwork split (`N² = 0.298`) and last-layer influence split (`N² = 0.211`) recover ~15–25% of true disjoint-sample noise (`N² = 1.140–1.534`).
3. **Exp 4 — Recursive Meta-FHS (Section 5):**
   - Applying FHS recursively to SAN's own candidate-scoring director across 12 source tasks (4 disjoint task subsets) zeroes spurious curriculum weights (`0/6` surviving rules on a matched permuted null) and cuts unseen held-out transfer RMSE at tight confirmation budget (`b=2`) from `0.3795` (Raw Meta-Ensemble) down to **`0.2159`** (matching optimal analytical FHS `0.2159`).
4. **Exp 5 — Closed-Loop Iterative FHS on Noisy Data (`san/fhs/loop.py`, [`results/closed_loop_results.json`](results/closed_loop_results.json)):**
   - Naive self-distillation degrades across rounds (F31 echo chamber), whereas cross-fitted residual peeling + Crystal→Neural feature injection (`IterativeFHSLoop`, $R=2$) drops OOD RMSE **16.9×** on masked 2+3-XOR (`3.551 → 0.210`, `F1: 0.57 → 1.00`, 13 FLOPs) and **3×** ID on masked 3-tier hierarchy, with **0 nodes / 0 FLOPs** on pure noise.
5. **Exp 6 — Adaptive Random-Noise Primitives (`san/fhs/noise_primitives.py`, [`results/noise_primitives_results.json`](results/noise_primitives_results.json)):**
   - Across 5 distinct zero-mean random noise characters + 5 matched pure-noise null controls (3 seeds = 30 runs), `IterativeFHSLoop(noise_primitive="auto")` achieves **30/30 (100%) autonomous diagnosis accuracy** (zero test peeking) and **0/15 false discoveries** on all 5 null controls:
     - `N1_Gaussian_Homoscedastic`: ID RMSE `0.171` vs. `0.694` (`Ens_Naive_L2`), `F1 = 1.00`.
     - `N2_HeavyTail_Outliers` (Student-$t$ + 6% $\pm 16\sigma$ spikes): ID RMSE **`0.127`** vs. `0.812` (`FHS_Euclidean_Fixed`) and `1.575` (`Ens_L2`); OOD catastrophic error drops `69.7% → 2.9%`.
     - `N3_Heteroscedastic_10x` ($10\times$ variance swing on $x_5, x_6$): ID RMSE **`0.277`** vs. `1.059` (`FHS_Euclidean_Fixed`), `1.225` (`FHS_Always_Huber`), and `1.694` (`Ens_L2`); OOD catastrophic error drops `72.1% → 5.7%`, `F1 = 1.00`.
     - `N4_Skewed_ZeroMean` ($90\%$ at $-0.45$, $10\%$ at $+4.05$): ID RMSE **`0.135`** (`|bias| = 0.034`) vs. `0.442` (`|bias| = 0.434`) for blind `FHS_Always_Huber` (and `0.035` vs. `0.414` on Null!).
     - `N5_Correlated_RandomField` (independent smooth GP per split): ID RMSE **`0.434`** vs. `0.757` (`Ens_L2`), `0` FP on Null (`0.244` vs. `0.631` `Ens_L2`).

---

## 4. Reproducibility

```bash
bash benchmarks/functional_hypersphere/replay.sh
python benchmarks/functional_hypersphere/run_closed_loop_experiment.py
python benchmarks/functional_hypersphere/run_noise_primitives_experiment.py
```
