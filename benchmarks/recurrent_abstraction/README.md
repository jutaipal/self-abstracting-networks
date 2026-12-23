# Twin-Replica Feedback Network (Track 1: Toy Mechanism & Prior-Addition Benchmark)

Research branch: `recurrent-abstraction` (branched from `main`, leaving `main` unchanged).  
Date: 2026-12-23.

## Design principles

Rather than bolting post-hoc statistical pipelines onto feedforward networks or restricting the implementation to biological hardware constraints, `TwinFeedbackNet` (`model.py`) combines **feedback/circularity** with **exact matrix "wheels"**:

1. **Two synchronized parallel replicas on disjoint data halves ($D_1, D_2$):** both run fast Adam + exact Variable Projection (VarPro) locally and periodically synchronize agreed directions (`cos > 0.5`). Disjoint agreement cancels sample noise and single-replica corruption spikes directly.
2. **Exact fast readout equilibrium + multivariate residual whitening ($\hat{\Sigma}_k^{-1/2}$):** ridge readouts are solved analytically with exact sandwich variances (`diag(P) - lam * row_sum(P^2)`) and unique symmetric residual-covariance whitening across contexts, ensuring $t_{k,m} \sim \mathcal{N}(0, I_C)$ even under correlated multi-context whole-label permutations.
3. **Zero-grounded self-calibrating cross-replica gate + shared/private RRR decomposition:** feature admission uses the rotation-invariant agreement $a_m = \langle t_{1,m}, t_{2,m} \rangle$, strictly zeroed below $\tau = \max(c\sqrt{C},\, \max_{a_j < 0}(-a_j))$ with smooth positive-part Empirical-Bayes shrinkage above $\tau$. Confirmed features are optionally decomposed into cross-replica rank-selected shared programs ($U V^\top$) plus gated sparse private context exceptions ($S$).
4. **Full-rank cross-replica excess-covariance residual feedback:** peeling confirmed predictions yields residuals $R_1, R_2$; the excess input covariance $\Delta_k = \frac{1}{n_k} P_\perp X_k^\top \operatorname{diag}(u_k - \bar{u}_k) X_k P_\perp$ has rank up to $d$ (avoiding the rank-$r$ collapse of linear $X^\top R$) and seeds dormant plastic slots strictly along directions where **both** halves independently exceed the negative spectral tail (`min(v^T D1 v, v^T D2 v) > cutoff`).
5. **Uniform prior addition (at start or mid-training):** prior features are simply rows of $W$ with an elastic stability tether and bounded cosine cone (`cos >= 0.55`). Adding new priors mid-training appends columns to $W$; fast VarPro readout immediately absorbs true priors while the cross-replica gate zeroes correlated/irrelevant decoy priors.

## Benchmark setup (`data.py`)

- Ambient input dimension $d = 48$, $C = 6$ output contexts (rank-2 shared programs + 4 sparse tissue-specific private exceptions), observation noise $\sigma = 0.5$, smooth thresholded activation $\operatorname{softplus}_6(x^\top w - \theta)$.
- **20 true orthogonal mechanisms:** 4 common strong anchors (amplitudes 7–24), 6 imperfect-prior active mechanisms (supplied at cosine 0.68–0.78), **4 missing rare strong mechanisms** (active on ~3–4% of examples, amplitudes 5–6.5, absent from priors), 2 moderate priors, 4 missing moderate mechanisms.
- **16 decoy priors (zero true effect):** 8 correlated decoys (cosine 0.65 with active features) + 8 independent decoys. Decoy counterfactual probes intervene strictly orthogonal to $W_{\text{true}}$ (`max |true_decoy_delta| < 1e-12`).
- **6 paired scenarios** across 12 fresh seeds (`62001–62012`, 636 fits; strictly disjoint from 2-seed development smoke `60901–60902`): `main_hybrid` ($n=2048$), `low_n_hybrid` ($n=768$), `mid_prior_add` (half priors injected at midpoint across all prior-aware models), `pure_denovo` (0 priors), `outlier_spike` (2% $\pm 25$ spikes in $D_1$ only), and `whole_label_perm` (permuted intact label vectors).

## Verified results (12 fresh seeds, `results/summary.tsv` & `results/paired.tsv`)

All metrics below are means over seeds `62001–62012`. `rare@95` is functional recovery of the 4 missing rare strong mechanisms exceeding the 95th percentile decoy amplitude; `dSpec` is fraction of 16 decoys with $\|\hat{\delta}\|_2 < 0.35$; `wild` is fraction of clean test errors $> 3\sigma$.

### Signal scenarios (`main_hybrid`, `mid_prior_add`, `pure_denovo`, `low_n_hybrid`)

| Scenario | Method | Clean MSE ↓ | Rare@95 ↑ | ImpPrior ↑ | Priv ↑ | Decoy RMS ↓ | dSpec ↑ | NetSkill ↑ | Wild ↓ | Sec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main_hybrid` ($n=2048$) | `sgd_random` | 0.813 | 0.35 | 0.92 | 0.79 | 0.170 | 0.95 | 0.46 | 0.087 | 0.94 |
| `main_hybrid` | `sgd_prior_init` | 0.779 | 0.40 | 0.86 | 0.77 | 0.144 | 0.98 | 0.49 | 0.083 | 0.93 |
| `main_hybrid` | `frozen_prior_rrr` | 11.166 | 0.06 | 0.51 | 0.52 | 1.506 | 0.09 | -0.11 | 0.433 | 0.02 |
| `main_hybrid` | `varpro_single` | 0.174 | 0.96 | 1.00 | 1.00 | 0.150 | 0.99 | 0.91 | 0.009 | 0.92 |
| `main_hybrid` | `twin_no_feedback` | 0.218 | 0.75 | 1.00 | 1.00 | 0.132 | 0.98 | 0.81 | 0.015 | 1.24 |
| `main_hybrid` | `twin_no_surprise` | **0.171** | 0.85 | 1.00 | 1.00 | 0.120 | 0.99 | 0.89 | **0.009** | 1.22 |
| `main_hybrid` | `twin_no_abstraction` | 0.188 | 0.90 | 1.00 | 1.00 | 0.125 | 0.98 | 0.87 | 0.011 | 1.25 |
| `main_hybrid` | `twin_full` | 0.175 | 0.90 | 1.00 | 1.00 | **0.109** | 0.99 | 0.88 | 0.010 | 1.38 |
| `mid_prior_add` ($n=2048$) | `sgd_prior_init` | 0.713 | 0.67 | 0.99 | 0.94 | 0.151 | 0.97 | 0.60 | 0.075 | 0.79 |
| `mid_prior_add` | `varpro_single` | 0.174 | 0.92 | 1.00 | 1.00 | 0.165 | 0.99 | 0.89 | 0.008 | 0.77 |
| `mid_prior_add` | `twin_no_surprise` | 0.176 | 0.90 | 1.00 | 1.00 | 0.098 | 1.00 | 0.88 | 0.010 | 1.08 |
| `mid_prior_add` | `twin_full` | 0.189 | 0.88 | 1.00 | 1.00 | 0.108 | 1.00 | 0.87 | 0.011 | 1.23 |
| `pure_denovo` ($n=2048$) | `sgd_random` | 0.996 | 0.31 | 0.76 | 0.71 | 0.196 | 0.89 | 0.43 | 0.107 | 0.75 |
| `pure_denovo` | `varpro_single` | 0.431 | 0.75 | 0.96 | 1.00 | 0.108 | 1.00 | 0.77 | 0.039 | 0.69 |
| `pure_denovo` | `twin_no_surprise` | **0.285** | **0.77** | 0.97 | 1.00 | **0.103** | 1.00 | **0.80** | **0.022** | 0.97 |
| `pure_denovo` | `twin_full` | 0.339 | 0.75 | 0.99 | 1.00 | 0.104 | 1.00 | 0.77 | 0.029 | 1.13 |
| `low_n_hybrid` ($n=768$) | `sgd_prior_init` | 2.179 | 0.21 | 0.85 | 0.58 | 0.393 | 0.60 | 0.35 | 0.235 | 0.35 |
| `low_n_hybrid` | `varpro_single` | **0.929** | **0.42** | 0.97 | 0.96 | 0.280 | 0.81 | **0.53** | **0.104** | 0.40 |
| `low_n_hybrid` | `twin_no_surprise` | 0.945 | 0.29 | 0.86 | 0.98 | 0.250 | 0.86 | 0.44 | 0.104 | 0.66 |
| `low_n_hybrid` | `twin_full` | 0.964 | 0.25 | 0.81 | 0.98 | **0.238** | **0.88** | 0.42 | 0.105 | 0.74 |

### Stress-test & null-safety scenarios (`outlier_spike`, `whole_label_perm`)

| Scenario | Method | Clean MSE ↓ | Rare@95 ↑ | Decoy RMS ↓ | dSpec ↑ | NetSkill ↑ | Wild ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `outlier_spike` (2% $\pm 25$ in $D_1$) | `sgd_prior_init` | 1.930 | 0.17 | 0.369 | 0.64 | 0.32 | 0.225 |
| `outlier_spike` | `varpro_single` | 3.073 | 0.23 | 0.734 | 0.16 | 0.36 | 0.246 |
| `outlier_spike` | `twin_no_surprise` | 1.591 | **0.31** | **0.201** | 0.94 | **0.38** | 0.152 |
| `outlier_spike` | `twin_full` | **1.386** | **0.31** | **0.201** | **0.96** | **0.38** | **0.145** |
| `whole_label_perm` (null) | `sgd_prior_init` | 22.127 | 0.00 | 0.343 | 0.67 | -0.02 | 0.583 |
| `whole_label_perm` | `varpro_single` | 33.905 | 0.00 | 1.508 | 0.07 | -0.34 | 0.634 |
| `whole_label_perm` | `twin_no_feedback` | **22.016** | 0.00 | **0.014** | **0.99** | **-0.00** | 0.579 |
| `whole_label_perm` | `twin_no_surprise` | 22.035 | 0.00 | **0.027** | **0.99** | **-0.00** | 0.579 |
| `whole_label_perm` | `twin_full` | 22.047 | 0.00 | 0.120 | 0.94 | -0.01 | 0.578 |

## Key demonstrated findings & honest negative results

1. **Fast exact readout equilibrium (`VarPro` + `Adam`) delivers the primary jump over end-to-end SGD:** on `main_hybrid`, clean MSE drops ~4.5× (`0.779 → 0.175`, 12/12 seeds), `rare@95` more than doubles (`0.40 → 0.90`, 11/12 seeds), and catastrophic `wild` errors drop ~8× (`0.083 → 0.010`). Mid-training prior addition succeeds seamlessly (`impP = 1.00`, `dSpec = 1.00`).
2. **Single-replica `varpro_single` collapses under null and spike stress tests; twin replicas fix both (12/12 seeds):** on `whole_label_perm`, `varpro_single` suffers severe overfitting (`MSE 33.905`, `decoy RMS 1.508`, `dSpec 0.07`), while `twin_no_surprise` maintains `MSE 22.035` (oracle `22.037`), `decoy RMS 0.027`, `dSpec 0.99`. On `outlier_spike`, `twin_full` cuts MSE from `3.073` to `1.386` (12/12) and raises `dSpec` from `0.16` to `0.96` (12/12).
3. **Excess-covariance residual feedback (`twin_full` vs. `twin_no_feedback`) significantly improves rare-missing discovery:** on `main_hybrid`, `rare@95` rises `+14.6 pp` (`0.750 → 0.896`, 95% CI `[+0.042, +0.250]`, 7/4/1 W/T/L) and `rare_net_skill` rises `+0.070` (`[+0.027, +0.118]`, 10/0/2).
4. **Negative ablation 1 — heavy squared-tail surprise hurts de novo accuracy and null calibration:** `twin_no_surprise` (gentle `sqrt` residual weighting) beat `twin_full` on `pure_denovo` MSE (`0.285` vs `0.339`, 9/3) and `whole_label_perm` `decoy_rms` (`0.027` vs `0.120`) while tying on `main_hybrid` and `outlier_spike`. Future work should keep gentle sublinear weighting and drop aggressive squared-tail surprise.
5. **Negative ablation 2 — 50/50 split loses low-$n$ power vs. full-$n$ `varpro_single`:** at $n=768$ (`low_n_hybrid`), splitting into two 384-row halves cuts rare hits per half, so `varpro_single` recovers more rare missing features (`0.42` vs `0.25–0.29`) at the cost of worse decoy RMS (`0.280` vs `0.238`, 12/12 seeds).
6. **Negative ablation 3 — cross-context RRR (`twin_full` vs. `twin_no_abstraction`) is regime-dependent:** it helped on `outlier_spike` (MSE `1.386` vs `1.734`, 10/0/2) and `whole_label_perm` (5/7/0), tied on `main_hybrid`, and slightly hurt `low_n_hybrid` `rare@95` (`0.250` vs `0.354`) where the estimated subspace is noisier.

## Limitations & next steps

- This is a Track 1 Gaussian vector synthetic benchmark (orthogonal true directions, known noise model), not DNA sequences or real gene expression; Track 2 (`PWM500 v2` + `vep-game-benchmarks`) remains pending.
- Even with twin replicas, `outlier_spike` MSE (`1.386`) remains well above oracle (`0.047`) because `_fit_ridge_half` uses un-Winsorized $Y_1$ in the ridge fit, inflating $\hat{\Sigma}_1$ on $D_1$.
- **Next architectural refinement before Track 2:** adopt `twin_no_surprise` (simpler, cleaner nulls, best `pure_denovo`) + test **cross-fitted $K$-fold / full-$n$ confirmed refit** to eliminate the 50/50 low-$n$ power penalty while preserving exact null safety, then port directly to `PWM500 v2` / `vep-game-benchmarks`.

## v2 Follow-up: Huber-Robust Ridge, Disjoint $K$-Fold Check, and Matrix Hasse Cover (`results_v2/`)

Tested on 12 fresh blind confirmatory seeds (`64001–64012`, 768 fits across 8 scenarios including rare TF-family `family_hasse_low_n` and `family_hasse_perm` at $n=768$):

- **Matrix Hasse Cover (`_kfold_readout_with_hasse`):** collapses each feature family $G_f$ into a pooled Level-1 parent ($z_{\text{parent}, f} = \sum_{m \in G_f} z_m$), gates Level-1 via the disjoint cross-replica U-statistic, tests individual family members as Level-2 exception (*ick*) children on strictly out-of-fold Level-1 residuals, verifies Hasse vs. member-only on out-of-fold MSE, and collapses back into a single executable readout matrix `B_exec` (zero extra inference cost; 100% reversible).
- **1-step IRLS Huber-robust ridge (`_fit_ridge_robust`):** leaves clean/permuted rows at weight `1.0` while smoothly downweighting $>4.5\times$ median-norm outlier spikes.

### Verified v2 confirmatory means (`results_v2/summary.tsv`, seeds `64001–64012`)

| Scenario | Method | Clean MSE ↓ | Tot ↑ | ImpP / FamGen ↑ | Rare@95 / Exc ↑ | Decoy RMS ↓ | dSpec ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `main_hybrid` ($n=2048$) | `sgd_prior_init` | 0.821 | 0.75 | 0.82 | 0.33 | 0.144 | 0.96 |
| `main_hybrid` | `varpro_single` | 0.189 | 1.00 | 1.00 | 1.00 | 0.151 | 0.99 |
| `main_hybrid` | `twin_v1_nosurp` | **0.172** | 1.00 | 1.00 | 1.00 | **0.115** | 0.99 |
| `main_hybrid` | `twin_v2_2h_hasse` | 0.210 | 0.97 | 1.00 | 0.94 | 0.126 | **1.00** |
| `main_hybrid` | `twin_v2_3f_hasse` | 0.407 | 0.79 | 0.96 | 0.67 | 0.145 | 0.98 |
| `pure_denovo` ($n=2048$) | `varpro_single` | 0.443 | 0.90 | 0.94 | 0.75 | 0.111 | 1.00 |
| `pure_denovo` | `twin_v2_2h_hasse` | **0.316** | **0.91** | 0.94 | **0.85** | **0.097** | **1.00** |
| `outlier_spike` (2% $\pm 25$) | `varpro_single` | 2.897 | 0.66 | 0.82 | 0.40 | 0.673 | 0.21 |
| `outlier_spike` | `twin_v1_nosurp` | 1.396 | 0.46 | 0.54 | 0.23 | 0.240 | 0.90 |
| `outlier_spike` | `twin_v2_2h_base` | **0.720** | 0.58 | 0.78 | 0.38 | **0.156** | **0.98** |
| `outlier_spike` | `twin_v2_2h_hasse` | 0.741 | 0.57 | 0.74 | **0.40** | 0.175 | **0.98** |
| `whole_label_perm` (null) | `varpro_single` | 34.690 | 0.08 | 0.12 | 0.04 | 1.444 | 0.11 |
| `whole_label_perm` | `twin_v1_nosurp` | 22.220 | 0.00 | 0.00 | 0.00 | 0.115 | 0.94 |
| `whole_label_perm` | `twin_v2_2h_hasse` | **22.089** | 0.00 | 0.00 | 0.00 | **0.005** | **1.00** |
| `family_hasse_low_n` ($n=768$) | `sgd_prior_init` | 1.388 | 0.38 | 0.19 | 0.33 | 0.492 | 0.49 |
| `family_hasse_low_n` | `varpro_single` | **0.436** | **0.61** | **0.40** | **0.85** | 0.438 | 0.43 |
| `family_hasse_low_n` | `twin_v2_2h_base` | 0.465 | 0.45 | 0.15 | 0.81 | 0.268 | 0.82 |
| `family_hasse_low_n` | `twin_v2_2h_hasse` | 0.447 | 0.55 | 0.38 | 0.62 | **0.248** | **0.84** |
| `family_hasse_perm` ($n=768$, null) | `varpro_single` | 18.055 | 0.10 | 0.16 | 0.00 | 2.466 | 0.04 |
| `family_hasse_perm` | `twin_v2_2h_hasse` | **11.814** | 0.00 | 0.00 | 0.00 | **0.110** | **0.96** |

### Key v2 conclusions (positive & negative)

1. **Huber-robust ridge (`_fit_ridge_robust`) is an unambiguous win:** cuts `outlier_spike` MSE nearly in half (`1.396 → 0.720–0.741`, 12/12 vs `varpro_single` and `sgd_prior_init`), improves `dSpec` to `0.98`, and tightens `whole_label_perm` `decoy_rms` to `0.005` (`dSpec = 1.00`).
2. **Matrix Hasse Cover genuinely helps on rare motif families — with one clear exception tradeoff:** on `family_hasse_low_n`, adding Hasse to `twin_v2_2h_base` raised `total_rec` `+10.4 pp` (`0.450 → 0.554`, CI `[+2.5, +19.2]`) and **2.6× boosted rare family-general recovery** (`0.146 → 0.382`, CI `[+9.7, +38.9]`, 8/3/1 W/T/L) while adding zero harm on unstructured scenarios and keeping `family_hasse_perm` `dSpec = 0.96`. **Tradeoff:** exception (`rare@95`) recovery dropped `0.812 → 0.625` (`0/5/7`) because pooling all 4 members into Level-1 lets the exception partially contaminate its own parent before Level-2 tests it.
3. **Negative findings on $K$-fold splitting:**
   - **Overlapping 2/3-fold replicas leak across shared folds** under permutations (caught by `test_family_hasse_permutation_rejects_decoy_families`): parallel replicas must train on strictly disjoint data.
   - **Strictly disjoint $K=3$ thirds (`twin_v2_3f_hasse`) hurt clean recovery** (`main_hybrid` MSE `0.407` vs `0.210`; `pure_denovo` MSE `1.367` vs `0.316`) because $n/3$ per replica starves rare-feature detector fitting vs. $K=2$ halves.

## Reproduce

```bash
cd benchmarks/recurrent_abstraction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest -v test_model.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run_benchmark.py --seeds 12 --start-seed 62001 --n-train 2048 --workers 4 --out-dir results
OPENBLAS_NUM_THREADS=1 python3 analyze.py results/raw.tsv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run_v2.py --seeds 12 --start-seed 64001 --n-train 2048 --workers 4 --out-dir results_v2
```
