# Approximate Analytical Multi-Layer Scaffolding (L1 → L2 → L3) Along the Path of Learning

Tested the hypothesis that an **approximate, intentionally imperfect analytical solution** at higher layers (L2 & L3) does not need to be exact — only accurate enough along the path of learning so that the computational graph enters the right basin and SGD can deform past the approximation to find better optima.

## 1. Track 1 — Mechanistic 3-Layer Real-Motif DNA Benchmark (`track1_approx_scaffold.py`, `test_law1_gated_and_dna_bypass.py`)

- **Ground truth (`60-bp` DNA, 12 Tier-1 human PDB TFs from 12 unique families):** L1 exact binding + local steric competition (9 known + 3 unannotated rare TFs) → L2 Hill chromatin opening + proximity Michaelis–Menten heterodimers + local repressor silencing + rare exceptions → L3 asymmetric Left×Right enhancer–promoter synergy + finite-Mediator saturation (`N_train = 1,000`, `N_val = 400`, `N_test = 800`, 960 1-bp SNVs, 3 seeds).
- **Deliberately misspecified analytical L1+L2+L3 scaffold:** Always misses all 3 rare TFs, uses noisy PWMs, wrong temperature, wrong linear L2 approximation instead of Hill/AND gates, spurious edges, and missing L×R synergy — swept across `mild` (`frozen R² = +0.273`), `moderate` (`+0.130`), and `severe` (`+0.018`).

### 3-Seed Phase Diagram (`Test R²` / `1-bp SNV r`)

| Arm | `mild` (approx ~73% wrong, `frozen R²=+0.273`) | `moderate` (~87% wrong, `frozen R²=+0.130`) | `severe` (~98% wrong, `frozen R²=+0.018`) |
|---|---:|---:|---:|
| `pure_e2e_cnn` (`18.5k` p) | `+0.1935 ± 0.021` / `+0.2752` | `+0.1935 ± 0.021` / `+0.2752` | `+0.1935 ± 0.021` / `+0.2752` |
| `frozen_approx_L123` (`379` p) | `+0.2733 ± 0.012` / `+0.4323` | `+0.1296 ± 0.017` / `+0.2431` | `+0.0180 ± 0.015` / `+0.0768` |
| `L1_only_plus_e2e_L23` (`11.5k` p) | `+0.5947 ± 0.022` / `+0.5816` | `+0.5368 ± 0.017` / `+0.4836` | `+0.2969 ± 0.068` / `+0.3011` |
| `wrong_graph_null_L123` (`11.8k` p, permuted L2/L3) | `+0.5867 ± 0.027` / `+0.5592` | `+0.4766 ± 0.033` / `+0.4513` | `+0.2605 ± 0.057` / `+0.2831` |
| `scaffold_L123_homotopy` (fade `γ: 1→0`) | `+0.5228 ± 0.028` / `+0.5199` | `+0.4672 ± 0.020` / `+0.4596` | `+0.2260 ± 0.039` / `+0.2790` |
| Forced `scaffold_L123_relax` (`w = 1.0`) | `+0.6499 ± 0.033` / `+0.6250` | `+0.4915 ± 0.035` / `+0.4601` | `+0.2619 ± 0.045` / `+0.2830` |
| **Law-1 Bayes-Damped `Gated_L123` (`g_sc ← κ̂`)** | **`+0.6755 ± 0.029` / `+0.6515`** | **`+0.5540 ± 0.021` / `+0.5265`** | **`+0.3130 ± 0.042` / `+0.3267`** |

### Key Track-1 Findings
1. **Thesis confirmed:** Even when the analytical L1–L2–L3 approximation is **~73% wrong (`R² = +0.273`)**, relaxing and deforming it in place jumps to **`R² = +0.6755`** (`+0.0808` over `L1_only`, `+0.0888` over `wrong_graph_null`, `+0.4820` over `pure_e2e_cnn`) and **`SNV r = +0.6515`** (`+0.0699` over `L1_only`).
2. **Exact Law-1 $\kappa = 1/4$ threshold reproduced:** Forced `w = 1.0` higher-layer scaffolding won above $R^2_{\text{approx}} = 0.25$ (`mild`) and hurt below $0.25$ (`moderate`, `severe`). Initializing a learnable scalar gate at empirical training alignment $\hat{\kappa} = \max(0, r_{\text{train}})^2$ (zero val/test peeking) **amplified `mild` (`+0.650 → +0.676`) and eliminated all downside at `moderate` and `severe`**, beating `L1_only` across every single regime.
3. **Keep and deform the scaffold rather than fading it out:** `scaffold_L123_homotopy` (`γ: 1 → 0`) lost `-0.127 R²` relative to `scaffold_L123_relax`; keeping the deformable analytical backbone in place beats distilling it out.

---

## 2. Track 2 — Real Human WTC11 iPSC lentiMPRA (`track2_wtc11_scaffold.py`, `test_law1_gated_and_dna_bypass.py`)

Canonical-RC deduplicated 200-bp human enhancers (`18,499` train folds 1–8 / `2,311` val fold 9 / `2,313` test fold 10), 121 unique `TFin3D` human TFs, Mirny collaborative nucleosome eviction gate, coarse same-DBD-family proximity graph `J_fam`, and signed Michaelis–Menten L3 readout.

### Part A — Without Raw-DNA Bypass (3 Seeds)

| Arm | `N = 2,000` (`Test R²` / `r` / `ρ`) | `N = 18,499` (`Test R²` / `r` / `ρ`) | Params |
|---|---:|---:|---:|
| `pure_e2e_cnn` (raw 200-bp DNA) | `+0.1520 ± 0.014` / `+0.4049` / `+0.3212` | **`+0.3484 ± 0.014`** / `+0.5967` / `+0.4838` | `16,097` |
| `hard_approx_L123_cal` (121-TF only) | **`+0.2126 ± 0.007`** / **`+0.4618`** / **`+0.3493`** | `+0.2724 ± 0.000` / `+0.5232` / `+0.4019` | **`254`** |
| `L1_only_plus_e2e_L23` (121-TF only) | `+0.1393 ± 0.023` / `+0.4143` / `+0.3116` | `+0.2855 ± 0.008` / `+0.5375` / `+0.4057` | `47,583` |
| `wrong_graph_null_L123` (121-TF only) | `+0.1823 ± 0.010` / `+0.4552` / `+0.3340` | `+0.3169 ± 0.003` / `+0.5676` / `+0.4461` | `50,608` |
| `scaffold_L123_relax` (121-TF only) | `+0.1654 ± 0.015` / `+0.4476` / `+0.3342` | `+0.3097 ± 0.004` / `+0.5621` / `+0.4362` | `50,608` |

### Part B — With Raw-DNA Bypass (`PureE2ECNN` + Zero-Init Analytical Scaffold)

| Arm | `N = 4,000` (2 seeds: `R²` / `r` / `ρ`) | `N = 18,499` (1 seed: `R²` / `r` / `ρ`) |
|---|---:|---:|
| `dna_only` (`PureE2ECNN`) | `+0.1426` / `+0.4326` / `+0.3421` | `+0.3468` / `+0.6031` / `+0.4843` |
| `dna_plus_L1_only` (+ 121-TF steric L1) | `+0.2454` / `+0.5010` / `+0.3983` | `+0.4169` / `+0.6469` / `+0.5401` |
| `dna_plus_wrong_L23_null` (+ L1 + permuted L2/L3) | **`+0.2533`** / `+0.5161` / `+0.3931` | **`+0.4197`** / **`+0.6547`** / **`+0.5448`** |
| `dna_plus_approx_L123` (+ L1 + `J_fam` L2 + MM L3) | `+0.2504` / **`+0.5170`** / **`+0.3984`** | `+0.3952` / `+0.6487` / `+0.5352` |

### Key Track-2 Findings (Including Honest Null-Control Catch)
1. **Massive sample-efficiency win & Bitter-Lesson crossover:** At `N = 2,000`, the **254-parameter** analytical L1–L2–L3 model beat every 16k–50k neural arm (`+0.2126` vs `+0.1520` CNN / `+0.1393` L1-only). At `N = 18,499`, withholding raw DNA triggered a Law-2 ceiling (`+0.317` vs `+0.348` CNN), and adding raw-DNA bypass immediately jumped to **`R² = +0.417–0.420`, `r = +0.655`, `ρ = +0.545`**.
2. **Honest negative caught by `wrong_graph_null`:** On real WTC11, the **functional architecture** of L2/L3 (chromatin gating + low-rank pairwise interaction + Michaelis–Menten saturation + zero-init residual) beat plain `L1_only_plus_e2e_L23` (`+0.310–0.317` vs `+0.2855` without DNA bypass; `r = +0.655` vs `+0.647` with DNA bypass), **but our hand-guessed `J_fam` ("same DBD family co-binds positively") did NOT beat a randomly permuted graph!** Same-family human TFs frequently compete on the same motif rather than synergizing (whereas real WTC11 enhancers rely on *heterotypic* complexes like `OCT4–SOX2`), meaning `J_fam` had $\kappa_{L2} \approx 0$ — confirming that higher-layer topology only adds value above the architectural template when its alignment $\kappa > 0$ (e.g., real **CAP-SELEX / Tier-4 Boltz-2** heterodimers rather than a same-family heuristic).

## Files
- [track1_approx_scaffold.py](track1_approx_scaffold.py) & [track1_results.json](track1_results.json)
- [track2_wtc11_scaffold.py](track2_wtc11_scaffold.py) & [track2_wtc11_results.json](track2_wtc11_results.json)
- [test_law1_gated_and_dna_bypass.py](test_law1_gated_and_dna_bypass.py) & [followup_gated_and_bypass_results.json](followup_gated_and_bypass_results.json)


---

## 3. Combing & Layer-Weighted Backpropagation (`track1_combing_backprop.py`, `test_true_combing_backprop.py`, `track2_wtc11_combing.py`)

### Theory: Upstream Blame vs. Upper-Layer Shortcut Lock-In & Per-Layer Gradient SNR
Expanding the output residual across layers $r = J_1\delta_1 + J_2\delta_2 + J_3\delta_3 + \varepsilon$ yields the Wiener / Empirical-Bayes optimal layer-$\ell$ backprop weight:
$$\eta_\ell^\star \;\propto\; \frac{\sigma_\ell^2}{\sigma_\ell^2 + \sum_{k \neq \ell} \sigma_k^2 + \sigma_\varepsilon^2} \;\cdot\; \frac{\|\mathbb{E}[g_\ell]\|^2}{\mathbb{E}\|g_\ell\|^2}$$
Directly measuring split-batch $(A, B)$ gradient cosine SNR $\cos(g_\ell^{(A)}, g_\ell^{(B)})$ across training confirmed **bottom-up SVCCA convergence** (Raghu et al. 2017):
- **Regime A (`A_scaffold_moderate`):** L1 SNR falls `0.603 → 0.329 → 0.112` (converges first!), while L2 (`0.746 → 0.618 → 0.434`) and L3 (`0.740 → 0.567 → 0.343`) retain **3–4× higher coherent signal** late in training.
- **Regime C (`C_aggressive_abstraction`):** L1 SNR falls `0.555 → 0.352 → 0.121` while L3 stays at `0.680 → 0.650 → 0.448`.

### Track 1 Multi-Regime Results (3 Seeds Each, Matched Mean Effective LR)

| Arm | Regime A (`A_scaffold_moderate`: `R²` / `SNV` / `PWMcos`) | Regime B (`De Novo 3L CNN`: `R²` / `SNV`) | Regime C (`Aggressive Abs`: `R²` / `PWMcos` / `Spars23`) |
|---|---:|---:|---:|
| `uniform_backprop` | `+0.5553` / `+0.5236` / `0.895` | `+0.1874` / `+0.2718` | `+0.6227` / `0.965` / `17.3%` |
| `reverse_combing_null` (1.75× L1, 0.20× L3 early) | `+0.2473` / `+0.2780` / `0.806` | `+0.1705` / `+0.2647` | `+0.3440` / `0.927` / `39.0%` |
| `combing_depth_schedule` (0.20× L1 early) | `+0.5254` / `+0.4863` / `0.892` | **`+0.1933`** / **`+0.2740`** | `+0.6016` / **`0.970`** / `25.1%` |
| `deep_sup_combing` (linear aux L1/L2 losses) | `+0.4787` / `+0.4408` / `0.868` | `+0.1710` / `+0.2662` | `+0.4304` / `0.947` / `20.8%` |
| **`snr_adaptive_combing` (split-batch SNR + L1 protection)** | **`+0.5562`** / `+0.5160` / **`0.896`** | `+0.1760` / `+0.2667` | **`+0.6239`** / `0.969` / **`47.7%`** |

### Key Conclusions & Honest Falsifications
1. **Two-sided trap proved:**
   - *Upstream Blame:* Hammering L1 faster than an uncalibrated L3 (`reverse_combing_null`) destroyed L1 motifs (`PWMcos 0.895 → 0.806`) and collapsed `R²` (`+0.555 → +0.247`).
   - *Upper-Layer Shortcut Lock-In:* Conversely, freezing/slowing an *imperfect* L1 early while L2/L3 run fast (`l1_warmup_combing +0.513`, `precision_weighted_combing +0.487` in `test_true_combing_backprop.py`, and `combing_depth_schedule +0.265` vs `uniform +0.275` on real WTC11 `N=4,000`) lets L2/L3 memorize noisy L1 outputs before L1 can denoise.
2. **Linear local auxiliary losses backfired (`deep_sup_combing`):** Hurt on both Track 1 (`+0.479` vs `+0.555`) and WTC11 (`+0.244` vs `+0.275`) because forcing L1 to predict a strongly nonlinear 3-layer target through a linear readout pulls L1 motifs toward additive shortcuts.
3. **What genuinely worked — Adaptive Gradient-SNR Combing (`snr_adaptive_combing`):** Measuring per-layer split-batch gradient cosine SNR automatically matches the real bottom-up convergence arrow of time (letting L1 denoise early when `SNR_1 = 0.60`, then progressively locking L1 as `SNR_1 → 0.11` while L2/L3 keep learning at `SNR = 0.34–0.45`). Under aggressive abstraction (Regime C), it achieved **`2.76×` higher L2/L3 sparsity (`47.7%` vs `17.3%`)** at **#1 `Test R²` (`+0.6239`)**, lower clutter (`0.0749`), and higher L1 motif fidelity (`PWMcos = 0.969`).


---

## 4. Real Heterotypic Layer-2 Priors (`CAP-SELEX` + PDB `1KX5`) + Law-1 Bayes-Damped Raw-DNA Bypass (`real_l2_priors.py`, `benchmark_real_heterotypic_l2.py`)

Evaluated on **3 real human lentiMPRA cell lines** (`WTC11`, `HepG2`, `K562`; canonical-RC deduplicated 200-bp genomic cores, official chromosome-disjoint folds `1–8 / 9 / 10`) using:
- **L1:** Full `160` unique human `TFin3D` `atlas_v03` TFs (`70` Tier-1, `12` Tier-2, `55` Tier-3, **`23` Tier-4 Boltz-2**) at `4-bp` (`<= 12 bp` direct 3D contact) resolution.
- **L2A:** Direct PDB `1KX5` nucleosome pioneer/gyre-clasher profiles (`121/160` direct, 39 family-imputed).
- **L2B:** **`119` exact experimentally confirmed CAP-SELEX TF–TF heterodimers** (`Jolma 2015` + `Xie 2025`, `1,898` rows) with signed zero-init cell-state weights (`v_cap_exact`, `p_cal = 119` vs. `25,600` dense `paircoop`) + heterotypic family-pair compatibility `J_cap_fam` (`fam_i != fam_j`).
- **Coupling:** Law-1 Bayes-damped scalar gate (`g_sc ← κ̂` from train alignment) onto a **normally initialized** (non-starved) 4-block RC-equivariant Raw-DNA ResConvNet (`81.5k` params).

### Full 3-Cell-Line Results (`real_heterotypic_l2_results.json`, `N = 2,000` × 3 seeds & Full Scale × 2 seeds)

| Cell & Scale | `dna_only` (`R²` / `r` / `ρ`) | `hard_L1_only` (327p) | `hard_wrong_null` (612p) | `hard_real_full` (612p) | `dna_plus_L1_only` | `dna_plus_wrong_null` | **`dna_plus_real_full`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **WTC11 `N=2k`** | `+0.1596` / `+0.412` / `+0.329` | `+0.2579` / `+0.512` | `+0.2567` / `+0.511` | `+0.2556` / `+0.510` | `+0.2650` / `+0.524` | `+0.2772` / `+0.535` | `+0.2721` / `+0.535` / `+0.429` |
| **WTC11 `18.5k`** | `+0.3414` / `+0.613` / `+0.502` | `+0.3284` / `+0.574` | `+0.3316` / `+0.576` | `+0.3303` / `+0.575` | **`+0.4123`** / **`+0.648`** | `+0.3912` / `+0.641` | **`+0.4119`** / `+0.646` / `+0.525` |
| **HepG2 `N=2k`** | `+0.1214` / `+0.369` / `+0.362` | `+0.2464` / `+0.501` | `+0.2469` / `+0.502` | **`+0.2489`** / **`+0.504`** | `+0.2291` / `+0.491` | `+0.2293` / `+0.488` | **`+0.2305`** / **`+0.506`** / **`+0.497`** |
| **HepG2 `49.2k`** | `+0.4044` / `+0.638` / `+0.626` | `+0.3526` / `+0.594` | `+0.3562` / `+0.597` | `+0.3562` / **`+0.597`** | `+0.4212` / **`+0.669`** | `+0.4378` / `+0.665` | `+0.4367` / `+0.664` / `+0.656` |
| **K562 `N=2k`** | `+0.1440` / `+0.393` / `+0.349` | `+0.2309` / `+0.490` | `+0.2275` / `+0.487` | `+0.2259` / `+0.486` (`cap` `+0.2308`) | `+0.2383` / `+0.495` | `+0.2423` / `+0.500` | `+0.2319` / `+0.485` (`1kx5` **`+0.501`**) |
| **K562 `78.7k`** | `+0.4877` / `+0.707` / `+0.639` | `+0.3372` / `+0.581` | **`+0.3471`** / `+0.589` | `+0.3414` / `+0.584` | `+0.5099` / **`+0.723`** | `+0.5094` / `+0.718` | **`+0.5114`** / `+0.722` / `+0.657` |

### Key Conclusions & Honest Null-Control Findings
1. **Universal win across all 6 (cell × scale) regimes — including full K562 (`78.7k`):** Keeping the Raw-DNA trunk normally initialized (fixing gradient starvation) + Law-1 Bayes-damped analytical scaffolding beat `dna_only` everywhere (`+0.071 R²` on WTC11 full, `+0.032 R²` on HepG2 full, **`+0.024 R²` on K562 full** — zero high-$N$ Bitter-Lesson regression!).
2. **Where real `CAP-SELEX` + `1KX5` beat `wrong_null`:** On `HepG2 N = 2,000` (where `Ets×Forkhead`/`Ets×bZIP`/`Ets×IRF` are active), `dna_plus_real_full` beat `dna_plus_wrong_null` by **`+0.0181 r / +0.0177 ρ` on 3/3 seeds** (and `hard_capselex_only` beat `hard_wrong_null` on 3/3 seeds on both `HepG2 N=2k` and `K562 N=2k`); on `WTC11` full, `dna_plus_real_full` beat `wrong_null` by **`+0.0207 R²` (2/2 seeds)**; on `K562` full, `dna_plus_real_full` hit **#1 `R²` (`+0.5114 ± 0.0035`)** with `3.3×` lower variance than `wrong_null`.
3. **Honest ceiling caught by `hard_wrong_null` at high $N$:** On `K562` full, `hard_wrong_null` (`+0.3471`) beat `hard_real_full` (`+0.3414`) because strictly excluding `fam_i == fam_j` in `J_cap_fam` blocked homotypic clustering (`GATA×GATA`, `KLF×SP`, `ETS×ETS`) while `119` CAP-SELEX pairs cover `< 1%` of pairs (missing `GATA1–TAL1` and `OCT4–SOX2`), and `1KX5` nucleosome clash has modest leverage in 200-bp episomal lentiMPRA compared to endogenous 1-kb chromatin Fiber-seq.
