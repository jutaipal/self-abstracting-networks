# Search-Floor + Finite-TF-Reservoir and Pure Discrete `C=10` Occupancy Models

Evaluates three occupancy physics regimes on identical scanned PWM inputs and splits through the four-cell GAME evaluator ([`evaluator.py`](evaluator.py)), directly testing whether adding a nonspecific DNA search floor ($\tau_{\text{ns}}$), finite TF copy-number reservoir ($N_k$), and/or pure discrete 0/1 integer binding eliminates residual neutral background wiggle without losing predictive power.

## 1. Biophysical Formulations (`search_floor_models.py`)

1. **Continuous baselines (`footprint_layer.py`)**:
   - `additive_pwm`: independent per-motif sigmoid occupancy sum (no 3D steric competition, no search floor, no molecule cap).
   - `continuous_c10_boltzmann`: occupancy-gated `C=10` 3D steric Boltzmann equilibrium (`w_comp = sigmoid(a) * exp(a)`), smooth everywhere without a hard search-energy dead-zone.

2. **Piecewise-smooth search-floor + finite TF reservoir (`SearchFloorReservoirC10Net`)**:
   - Excess specific affinity above a per-TF nonspecific DNA search floor $\tau_{\text{ns}, k}$:
     $$w_{\text{eff}}(k, s, g) = \operatorname{ReLU}\!\left(e^{a(k, s, g)} - e^{\tau_{\text{ns}, k}}\right)$$
     Whenever $a \le \tau_{\text{ns}, k}$, $w_{\text{eff}} = 0$ identically $\implies p = 0.0$ and exact $0.0$ SNV delta.
   - Finite TF molecule reservoir $N_k = 1 + \operatorname{softplus}(\text{raw\_N}_k) \ge 1$ with sequence-wide demand $D_k = \sum_{s, g} w_{\text{eff}}(k, s, g)$ and `C=10` 3D steric competition $c_{\text{net}}$:
     $$p(k, s, g) = \frac{w_{\text{eff}}(k, s, g)}{Z_k / N_k + w_{\text{eff}}(k, s, g) + \operatorname{ReLU}(D_k - w_{\text{eff}}) / N_k + \kappa\, c_{\text{net}}(k, s, g)}$$
     Because $N_k \ge 1$ and $Z_k > 0$, this guarantees both **Pauli site exclusion** ($p \le 1$, no self-suppression on a single strong site) and an **exact sequence-wide molecule cap** ($\sum_{s, g} p(k, s, g) \le N_k$).
   - Per-TF $\tau_{\text{ns}, k}$ is initialized purely from **unlabeled** training DNA background quantiles (`calibrate_search_floor_from_dna`: `q = 0.998` for fixed PWMs, `0.97` for de-novo filters) so heterogeneous motif widths (5–23 bp) avoid dead-ReLU initialization without peeking at labels.
   - `discrete_ste_c10`: straight-through estimator variant (`ste_binary=True`) emitting hard $\{0, 1\}$ forward occupancies while passing smooth search-floor gradients backward.

3. **Pure discrete integer binding (`PureDiscreteC10Model`)**:
   - Hard search-floor cutoff ($a > \tau_{\text{ns}, k}$), greedy highest-affinity discrete placement respecting integer molecule budgets $\text{max\_copies}_k$ and `C=10` 3D steric clash overlap threshold (`clash_thr`, allowing opposite-groove co-binding), plus closed-form ridge (regression) or L2 logistic (classification) readout on exact integer bound counts and opposite-groove pair count.
   - Evaluated in two modes:
     - `discrete_hard_from_sfr`: inherits trained scanner, `aff_scale`/`aff_bias`, per-TF $\tau_{\text{ns}}$, and copy budgets from `search_floor_reservoir_c10` (selecting `tau_shift` and `clash_thr` on validation loss).
     - `discrete_hard_standalone` (fixed-PWM tasks): **zero backpropagation** — raw fixed PWMs + raw TFin3D footprints, selecting only a global threshold spec (unlabeled quantile `q` or scalar `tau`) and global integer `max_copies` on validation loss.

## 2. Unit Tests (`test_search_floor_models.py`)

All 5 invariant suites passed (`OMP_NUM_THREADS=1`):
- **Exact zero-wiggle below search floor**: on 15 sub-floor 1-bp background SNVs, `continuous_c10_boltzmann` wiggled (`max |Δ| = 4.15e-4`), whereas `search_floor_reservoir_c10`, `discrete_ste_c10`, and `discrete_hard` all gave exact **`0.0`** sub-floor occupancy and exact **`0.0`** SNV delta.
- **Exact finite reservoir cap**: single strong site retains `p = 0.999` (no self-suppression); 8 strong repeated sites cap at `sum p = 2.166 <= 3.0` (`SearchFloorReservoirC10Net`) and exact integer `2` copies for budget `2` (`PureDiscreteC10Model`).
- **3D steric clash vs. opposite-groove co-binding**: real TFin3D `SPI1`–`SPI1` same-groove overlap (`clash = 0.678 > 0.45`) is blocked, while opposite-groove `SPI1`–`SOX4` (`clash = 0.341 < 0.45`, `opp = 2.065`) co-binds.
- **Reverse-complement equivariance & gradients**: `SearchFloorReservoirC10Net` RC diff `5.36e-7` (`p` diff `5.96e-7`), `PureDiscreteC10Model` RC diff `0.00e+00`, finite non-zero gradients on `tau_ns`, `raw_N`, `raw_Z`, and `scanner.weight`.
- **Native == live localhost GAME HTTP equivalence**: exact **`0.0`** `max_pred_diff` and **`0.0`** `max_metric_diff` for both `search_floor_reservoir_c10` and `discrete_hard_from_sfr`.

## 3. Four-Benchmark Evaluation Results

Full raw outputs: [`search_floor_benchmark_results.json`](search_floor_benchmark_results.json) and [`search_floor_benchmark.log`](search_floor_benchmark.log). All runs executed single-threaded on CPU (`OMP_NUM_THREADS=1`, seed `17`).

### Benchmark 1 — `vep_3d_cooccupancy_unseen_pairs` (8 real TFin3D TFs, 10 unseen pairs, 400/120/240)

| Model | Params | Fit (s) | Unseen `seq_r` | Unseen `R²` | `SNV_r` | `SNV_slope` | `null_rms` | `null_med` | `null_p95` | `null/causal` | Exact-0 null SNVs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `additive_pwm` | 33 | 2.3 | 0.841 | 0.697 | 0.948 | 0.628 | 0.0231 | 0.0011 | 0.0258 | 0.0020 | 0% |
| `continuous_c10_boltzmann` | 41 | 9.9 | 0.890 | 0.768 | **0.973** | 0.636 | 0.0281 | 0.0007 | 0.0317 | 0.0030 | 0% |
| **`search_floor_reservoir_c10`** | 65 | 11.0 | **0.919** | **0.812** | 0.946 | 0.626 | **0.0113** | **0.0000** | **0.0000** | **0.0005** | **97.5%** |
| `discrete_ste_c10` | 65 | 11.7 | 0.841 | 0.671 | 0.892 | 0.490 | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **100%** |
| `discrete_hard_from_sfr` | 10 | 0.6 | 0.790 | 0.618 | 0.791 | 0.578 | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **100%** |
| **`discrete_hard_standalone`** | **12** | 5.8 | 0.859 | 0.735 | 0.936 | **0.766** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **100%** |

- `search_floor_reservoir_c10` leads total unseen-pair accuracy (`R² = 0.812`, `+0.044` over `continuous_c10_boltzmann` and `+0.115` over `additive_pwm`) while cutting `null_rms` **2.5×**, `null/causal` energy **6×**, and setting `97.5%` of neutral SNVs to exact `0.0` (`null_p95 = 0.0000`, `99.9%` of positions exact zero).
- `discrete_hard_standalone` (`tau=0.0, max_copies=2`, 12 params, zero backprop) outperforms `additive_pwm` (`R² 0.735 vs 0.697`), achieves the sharpest SNV slope (`0.766`), and eliminates `100%` of neutral wiggle (`null_rms = 0.0000`).

### Benchmark 2 — `feature_kept_sahu_soft_pwm` (1,500 real 80-bp human Sahu sequences, 48-word quantitative truth incl. 16 null decoys, realistic soft PWMs with 6/7 mismatch clutter; zero weight/active-status leakage)

| Model | Params | Fit (s) | `seq_r` | `R²` | Redraw RMS (Unif / Markov) | `SNV_r` | `SNV_slope` | `null_rms` | `null_med` | `null/causal` | Exact-0 null SNVs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `additive_pwm` | 185 | 3.4 | 0.475 | 0.214 | 0.825 / 0.921 | 0.520 | 0.180 | 0.2014 | 0.1050 | 0.2812 | 0% |
| `continuous_c10_boltzmann` | 193 | 42.8 | 0.690 | 0.462 | 0.593 / 0.491 | 0.777 | 0.488 | 0.1278 | 0.0119 | 0.0217 | 0% |
| `search_floor_reservoir_c10` | 331 | 49.9 | 0.562 | 0.306 | 0.920 / 0.904 | 0.599 | 0.388 | 0.2828 | 0.0936 | 0.1250 | 0% |
| `discrete_ste_c10` | 331 | 47.9 | 0.537 | 0.287 | 0.826 / 0.771 | 0.547 | 0.327 | 0.2650 | 0.0000 | 0.1305 | 55.6% |
| `discrete_hard_from_sfr` | 48 | 18.2 | 0.648 | 0.339 | 1.249 / 1.242 | 0.527 | 0.313 | 0.1549 | 0.0296 | 0.0375 | 47.5% |
| **`discrete_hard_standalone`** | **50** | 18.4 | **0.811** | **0.647** | **0.000 / 0.000** | **0.905** | **0.815** | **0.0000** | **0.0000** | **0.0000** | **100%** |

- **Positive result**: `discrete_hard_standalone` (`tau=2.0, max_copies=4`, zero backprop) solves the post-feature-keeping wiggle completely (`redr_rms = 0.000 / 0.000` on both uniform and Markov site-preserving redraws, `null_rms = 0.0000`, `z0 = 100%`) while beating `continuous_c10_boltzmann` by **`+0.185 R²`** (`0.647 vs 0.462`) and lifting `SNV_slope` from `0.488` to **`0.815`**.
- **Negative result**: gradient-trained `search_floor_reservoir_c10` failed to push per-motif `tau_ns` above 6/7 mismatch scores (`median tau = -1.73`, `R² = 0.306`, `z0 = 0%`). When many rare 7-mers have only a handful of exact carriers in mini-batches, SGD leaves $\tau_{\text{ns}}$ below 1-mismatch clutter so weak hits act as noisy proxies; explicit validation-set threshold selection (`discrete_hard_standalone`) avoids this trap.

### Benchmark 3 — `exp_sahu_signal_vs_shuffle` (Real human STARR-seq vs. shuffled, 700/class, 48 Tier-1 human TF PFMs + TFin3D footprints)

| Model | Params | Fit (s) | AUROC | AUPRC | `dinuc_full` ΔAUROC | Diagnostics |
|---|---:|---:|---:|---:|---:|---|
| `additive_pwm` | 193 | 5.1 | 0.6742 | **0.7057** | -0.1485 | continuous |
| `continuous_c10_boltzmann` | 201 | 32.1 | 0.6310 | 0.6824 | -0.0916 | continuous |
| `search_floor_reservoir_c10` | 345 | 38.5 | 0.6491 | 0.6986 | -0.1816 | `z_occ=0.998`, `tau=-5.50`, `N=2.57` |
| `discrete_ste_c10` | 345 | 37.0 | 0.6464 | 0.6742 | -0.2327 | `z_occ=1.000`, `tau=-5.37`, `N=2.51` |
| `discrete_hard_from_sfr` | 50 | 14.8 | 0.6541 | 0.6670 | -0.1547 | `8.42` sites/seq (`shift=0.0`) |
| **`discrete_hard_standalone`** | **52** | 48.1 | **0.6815** | 0.6869 | -0.2149 | **`q=0.998, max_copies=2`**, `9.85` sites/seq |

- On real human STARR-seq enhancers with known Tier-1 human PFMs, **`discrete_hard_standalone`** (`q=0.998`, integer copy cap `2`, discrete `C=10` clash exclusion, 52 params, zero backprop) achieved the **highest AUROC (`0.6815`)**, beating `additive_pwm` (`0.6742`) and beating `continuous_c10_boltzmann` (`0.6310`) by **`+0.0505` AUROC**, while dropping sharply (`-0.2149`) under dinucleotide shuffling (confirming motif-driven prediction rather than composition shortcutting).
- Initializing `search_floor_reservoir_c10` via unlabeled background quantiles (`q = 0.998`) fixed an earlier dead-ReLU failure (`0.5897` when `init_tau = -0.5` killed 100% of long 15–23 bp human PFMs) and lifted it above `continuous_c10_boltzmann` (`0.6491 vs 0.6310`).

### Benchmark 4 — `exp_dream_demo` (Real measured yeast promoter expression, 6,369 sequences, 32 de-novo learned filters — NO known PFMs)

| Model | Params | Fit (s) | `seq_r` | `R²` | `dinuc_full` Δr | Diagnostics |
|---|---:|---:|---:|---:|---:|---|
| `additive_pwm` | 1,281 | 12.4 | 0.563 | 0.316 | -0.032 | continuous |
| `continuous_c10_boltzmann` | 3,625 | 120.8 | 0.554 | 0.295 | -0.064 | continuous |
| **`search_floor_reservoir_c10`** | 3,721 | 135.3 | **0.571** | **0.322** | **-0.081** | **`z_occ=0.832`**, `tau=-0.21`, `N=2.64` |
| `discrete_ste_c10` | 3,721 | 128.0 | 0.032 | -1.135 | -0.053 | collapsed (`z_occ=1.000`) |
| `discrete_hard_from_sfr` | 34 | 145.5 | 0.413 | 0.170 | +0.017 | `8.79` sites/seq (`shift=1.5`) |

- **Positive result**: On real experimental yeast expression with de-novo motif discovery, **`search_floor_reservoir_c10` wins overall** (`seq_r = 0.571`, `R² = 0.322`), outperforming both `additive_pwm` (`0.563 / 0.316`) and `continuous_c10_boltzmann` (`0.554 / 0.295`) while zeroing `83.2%` of all positions and showing the strongest motif-dependence under dinucleotide shuffling (`dinuc_dr = -0.081`).
- **Negative result**: Pure discrete models hurt when discovering motifs de novo or when graded weak-site affinity matters — `discrete_ste_c10` collapsed completely (`R² = -1.135`) due to hard binary gradient starvation on random initial filters, and post-hoc binarization (`discrete_hard_from_sfr`) lost nearly half the explained variance (`R² = 0.170 vs 0.322`).

## 4. Summary & Practical Takeaway

- **Does adding a nonspecific search floor + finite TF copy reservoir help with background wiggle?** **Yes.** Unlike 3D steric footprints alone (which leave isolated sub-threshold bases leaking smooth tails, `0%` exact-zero neutral SNVs), a search-floor dead-zone eliminates wiggle structurally: `search_floor_reservoir_c10` zeroes `83%–99.9%` of positions, cuts `null_rms` 2.5× and `null/causal` energy 6× (`97.5%` exact-zero neutral SNVs) on `vep_3d_cooccupancy_unseen_pairs` while winning total `R²` (`0.812`), and wins de-novo `exp_dream_demo` (`R² = 0.322`).
- **Does a pure discrete model make sense?** **Yes — when motifs are known (fixed PWMs/PFMs), with a clear boundary condition.** `discrete_hard_standalone` achieved exact `0.0000` background-redraw and neutral-SNV wiggle (`z0 = 100%`), beat every continuous baseline on both `feature_kept_sahu_soft_pwm` (`R² = 0.647 vs 0.462`) and real human STARR-seq (`AUROC = 0.6815 vs 0.6742 / 0.6310`), and matched graded SNV ranking with superior calibration slope (`0.766` / `0.815`). However, pure discrete models fail at de-novo motif discovery (`discrete_ste_c10` collapse on DREAM) and lose accuracy where continuous graded affinity drives output (`exp_dream_demo` `R² = 0.170 vs 0.322`, `vep_3d` `0.735 vs 0.812`).
- **Best hybrid path forward**: use `SearchFloorReservoirC10Net` (calibrated via unlabeled background quantiles, optionally with a gentle sparsity/L1 pressure pushing $\tau_{\text{ns}}$ upward) to learn or refine motifs end-to-end without gradient collapse, and use validation-calibrated hard search-floor cutoffs (`PureDiscreteC10Model` or elevated $\tau_{\text{ns}}$) whenever strict zero-wiggle invariance is required on known motif catalogs.

## 5. Adjustable Low-Weight Nucleosome Competition (`NucleosomeCompetitionField`)

Added [`NucleosomeCompetitionField`](search_floor_models.py) as an optional (`use_nucleosome=True`) module inside `SearchFloorReservoirC10Net` (`K + 5` extra parameters):
- **RC-symmetric weak sequence specificity** (`a_nuc`): GC vs. AT stiffness (`w_gc`), poly(dA:dT) tract exclusion (`w_polyA`), and zero-mean 10.5-bp helical rotational phasing (`w_rot`), over a `49-bp` core dyad window (`nuc_half_window=24`, configurable up to `73` for 147 bp on longer windows).
- **Adjustable concentration-like coupling** $\alpha_{\text{nuc}} = \operatorname{softplus}(\text{raw\_alpha\_nuc} - \text{alpha\_shift})$, initialized very low (`init_alpha_nuc = 0.02`) and zero-anchored at `raw_alpha_nuc = 0` so AdamW weight decay never inflates $\alpha_{\text{nuc}}$ toward `softplus(0) = 0.693`.
- **Mirny (2010) collaborative eviction**: TFs inside a nucleosome window multiply $(1 + q_i)$ into $Z_{\text{TF, window}}$, exponentially displacing the nucleosome when 2+ TFs co-occur (`p_nuc = w_nuc / (w_nuc + Z_TF_window)`), with per-TF nucleosome sensitivity $s_{\text{nuc}, k} = \operatorname{sigmoid}(\text{raw\_nuc\_sens}_k)$ (pioneer TFs can learn $s_{\text{nuc}, k} \to 0$) and leave-self-out steric pressure $B_{\text{nuc}} \ge 0$ preserving both exact zero sub-floor occupancy and the exact finite reservoir cap $\sum_{s, g} p \le N_k$.

### Unit Verification (`test_search_floor_models.py`)
- `alpha_nuc -> 0` recovers the naked-DNA model to `< 1e-6`; GC-rich `p_nuc = 0.959` vs. poly(dA:dT) `0.008`; matched-composition 10.5-bp in-phase affinity `+2.63` vs. anti-phase `+1.24`.
- **Mirny collaborative boost**: adding a non-overlapping partner TF 22 bp away (outside the 17-bp 3D TF-TF kernel) drops `p_nuc` from `0.215 → 0.007` and boosts TF 1 occupancy `0.911 → 0.964` (`0.0` interaction on naked DNA).
- Exact RC equivariance (`< 1e-5`), finite non-zero gradients on all nucleosome parameters, and exact `0.0` Native == live localhost GAME HTTP equivalence.

### Controlled A/B Benchmark (`run_nucleosome_benchmark.py`, `init_alpha_nuc = 0.02`)

Full raw outputs: [`nucleosome_benchmark_results.json`](nucleosome_benchmark_results.json) and [`nucleosome_benchmark.log`](nucleosome_benchmark.log).

| Benchmark | Model | Params | Fit (s) | Primary Metric | Variant / Shuffle Control | Learned Nucleosome State |
|---|---|---:|---:|---|---|---|
| **`vep_nuc_collaborative`** (Mirny chromatin truth, 400/120/240) | `sfr_c10_no_nuc` | 65 | 12.1 | `seq_r=0.987`, `R²=0.967` | `SNV_r=0.922`, `slp=0.835`, `null_rms=0.0626`, `n/c=0.0045`, `z0=98%` | — |
| | **`sfr_c10_with_nuc`** | 78 | 13.3 | **`seq_r=0.991`, `R²=0.981`** | **`SNV_r=0.930`, `slp=0.884`, `null_rms=0.0593`, `n/c=0.0037`**, `med=0.0000`, `z0=68%` | **`alpha=0.091`** (4.5× up), `pnuc=0.093`, `w(gc/pA/rot)=+1.05/+1.28/+1.69`, `basal=+0.99` |
| **`vep_3d_cooccupancy`** (naked-DNA control, 400/120/240) | `sfr_c10_no_nuc` | 65 | 9.4 | `seq_r=0.919`, `R²=0.812` | `SNV_r=0.946`, `slp=0.638`, `null_rms=0.0171`, `n/c=0.0012`, `z0=96%` | — |
| | `sfr_c10_with_nuc` | 78 | 13.7 | `seq_r=0.919`, `R²=0.813` | `SNV_r=0.946`, `slp=0.639`, `null_rms=0.0172`, `med=0.0000`, `n/c=0.0012`, `z0=21%` | **`alpha=0.015`** (shrank), `pnuc=0.005`, `basal=-0.09` |
| **`exp_sahu_signal_vs_shuffle`** (real human STARR-seq, 48 PFMs) | `sfr_c10_no_nuc` | 345 | 30.9 | `AUROC=0.6491`, `AUPRC=0.6986` | `dinuc_dAUC=-0.1816` | — |
| | **`sfr_c10_with_nuc`** | 398 | 39.5 | **`AUROC=0.6512`, `AUPRC=0.6989`** | `dinuc_dAUC=-0.1893` | **`alpha=0.030`**, `pnuc=0.019`, `w(gc/pA/rot)=+0.75/+0.55/+0.72`, `basal=+0.51` |
| **`exp_dream_demo`** (real yeast promoters, 6,369 seqs, 32 learned filters) | `sfr_c10_no_nuc` | 3,721 | 120.2 | `seq_r=0.551`, `R²=0.298` | `dinuc_dr=-0.095` | — |
| | **`sfr_c10_with_nuc`** | 3,758 | 140.6 | **`seq_r=0.564`, `R²=0.318`** | `dinuc_dr=-0.059` | `alpha=0.020`, `pnuc=0.001`, **`w_polyA=+1.06`** (grew from `+0.60`), `basal=-0.13` |

### Honest Assessment of the Nucleosome Term
- **Works as designed**: starting at very low `alpha_nuc = 0.02` lets the nucleosome term self-adjust upward where chromatin competition is present (`4.5×` growth on `vep_nuc_collaborative` cutting unexplained variance from `3.3% → 1.9%` and lifting `SNV_slope` `+0.049`; slight growth to `0.030` on human STARR-seq `+0.0021` AUROC) while shrinking down on naked DNA (`0.015`, preserving `R² = 0.813` and `null_rms = 0.0172`).
- **Expected distributed micro-wiggle trade-off**: on naked DNA (`vep_3d_cooccupancy`), even a small `alpha_nuc = 0.015` introduces ~`1e-5` distributed sequence-wide perturbations when a background mutation alters GC/dinucleotide balance, reducing the strict `< 1e-7` exact-zero neutral SNV fraction from `96% → 21%` while leaving `null_rms` (`0.0172`) and `null_med` (`0.0000`) unchanged.
- **Single-seed DREAM caveat**: on `exp_dream_demo`, `sfr_c10_with_nuc` gained `+0.020 R²` (`0.298 → 0.318`) with `w_polyA` rising to `+1.06`, but `alpha_nuc` remained small (`0.020`) and the gain is within typical single-seed de-novo SGD variance (`~±0.015 R²`, cf. `0.322` in Section 3 under a different RNG stream); multi-seed runs on longer genomic sequences (> 150 bp, where full 147-bp nucleosome positioning operates) are needed to quantify the true in-vivo nucleosome gain.

## 6. Full-Dataset 147-bp Flanked Nucleosome Audit (`no_nuc` vs `flat_nuc` vs `spec_nuc`)

To test whether a full **147-bp nucleosome** (`nuc_half_window = 73`) masking an 80-bp variable insert produces a measurable effect across the entire datasets — and to separate **sequence-blind 147-bp steric masking + Mirny multi-TF collaborative eviction (`flat_nuc`, `w_gc = w_polyA = w_rot = 0` frozen)** from **intrinsic nucleosome sequence specificity (`spec_nuc`)** — we updated [`SearchFloorReservoirC10Net`](search_floor_models.py) and [`NucleosomeCompetitionField`](search_floor_models.py) with:
1. **Constant 100-bp flanks (`left_flank`, `right_flank`, `280 bp` total)** so every 147-bp dyad overlapping the 80-bp insert wraps continuous DNA (zero artificial zero-padding): DREAM preserves its exact 17-bp 5' (`TGCATTTTTTTCACATC`) and 13-bp 3' (`GGTTACGGCTGTT`) assay flanks extended to 100 bp; Sahu uses RC-symmetric 100-bp neutral flanks.
2. **Separated chemical potential `mu_nuc` and coupling gate `alpha_nuc`**: `calibrate_search_floor_from_dna` initializes `mu_nuc` to unlabeled training `median(log Z_TF_window)` so `cov_nuc` starts responsive near `~0.5` even with `K = 32–48` TFs (eliminating dead-sigmoid saturation at `cov = 0.0005`), while `alpha_nuc` starts low (`0.05`) and scales both `B_nuc` and `w_nuc_basal`.

Full raw outputs: [`flanked_nucleosome_full_results.json`](flanked_nucleosome_full_results.json), [`flanked_nucleosome_full.log`](flanked_nucleosome_full.log), [`run_flanked_nucleosome_full.py`](run_flanked_nucleosome_full.py), and [`run_flanked_sahu_full.py`](run_flanked_sahu_full.py).

### 6.1 Model-Free Dataset-Wide 147-bp Biophysical Scan
- **Full DREAM (`N = 5,197` intact unique yeast promoters, real flanks extended to 100 bp)**:
  - Strong composition/NDR signal in the data itself: 147-bp `f_gc` has `r = +0.3551` (`t = +27.37`); controlling for GC in standardized multiple regression, **`f_polyA` has a strong positive partial effect (`β_gc = +1.616`, `β_polyA = +0.962`)**, while 10.5-bp rotational phasing is null (`β_rot = +0.0002`).
  - A 5-feature 147-bp nucleosome-ONLY ridge predictor explains **`r = 0.4074`, `R² = 0.1653`** on held-out DREAM test promoters.
- **Full Sahu (`N = 30,000`: 15,000 `a_signal.seq` + 15,000 `80bpshuffled.seq`)**:
  - Marginal composition is near chance: `f_gc` `AUROC = 0.4979` (`z = -0.47`), `f_polyA` `AUROC = 0.5084` (`z = +2.15`).
  - **Positional confounder caught**: `a_signal.seq` has anchored positional GC/AT shifts across positions `0..79` (e.g. `pos 16..23: +3.67%` GC, `pos 64..71: -5.17%` GC), which creates a spurious spatial-mean 10.5-bp cosine score (`AUROC = 0.5784`).
  - Controlling for positional and dinucleotide composition via translation-invariant per-sequence FFT (`n_fft = 105`, `k = 10` = exact `10.5 bp`, `N = 15,000` vs exact dinucleotide shuffles) leaves a real but weak **`+4.6%` power enrichment (`ratio = 1.0460`, `z = +3.97`)**.

### 6.2 Full-Dataset 3-Way Model Comparison (`100-bp flanks`, `147-bp nucleosome`, `init_alpha_nuc = 0.05`)

| Dataset | Arm | Params | Fit (s) | Primary Test Metric | Secondary / Shuffle | Learned Nucleosome State |
|---|---|---:|---:|---|---|---|
| **Full Sahu STARR-seq** (`N = 30,000`: 18,018 / 5,950 / 6,032, 48 fixed human PFMs, 8 ep, seed 17) | `no_nuc` | 345 | 441.1 | `AUROC = 0.70175`, `AUPRC = 0.71631` | `val_bce = 0.62231`, `dinuc_dAUC = -0.19155` | — |
| | **`flat_nuc`** (sequence-blind 147-bp masking + Mirny eviction) | 396 | 641.9 | **`AUROC = 0.70444`** (`+0.00269`), **`AUPRC = 0.71874`** (`+0.00243`) | **`val_bce = 0.62056`**, `dinuc_dAUC = -0.19244` | **`alpha = 0.153`** (`3.1×` up), `cov = 0.379`, `w(gc/pA/rot) = 0/0/0`, `basal = +1.506` |
| | **`spec_nuc`** (+ GC / poly-A / 10.5-bp specificity) | 399 | 624.4 | **`AUROC = 0.70539`** (`+0.00364` vs `no`, `+0.00095` vs `flat`), **`AUPRC = 0.71882`** (`+0.00251` vs `no`, `+0.00008` vs `flat`) | `val_bce = 0.62103`, `dinuc_dAUC = -0.18999` | **`alpha = 0.124`** (`2.5×` up), `cov = 0.499`, `w(gc/pA/rot) = +1.27/+1.60/+0.63`, `basal = +1.626` |
| **Full DREAM yeast promoters** (`N = 5,197`: 3,129 / 1,011 / 1,057, 32 trainable 9-bp filters, 25 ep, 3 seeds 17–19) | **`no_nuc`** | 3,721 | 41.6/seed | **`r = 0.5547 ± 0.0152`, `R² = 0.3052 ± 0.0175`** | `dinuc_dr = -0.0977` | — |
| | `flat_nuc` | 3,756 | 76.1/seed | `r = 0.5398 ± 0.0189`, `R² = 0.2866 ± 0.0235` | `dinuc_dr = -0.0594` | `alpha = 0.034` (shrank), `cov = 0.654`, `basal = -0.305` |
| | `spec_nuc` | 3,759 | 74.9/seed | `r = 0.5444 ± 0.0073`, `R² = 0.2920 ± 0.0100` | `dinuc_dr = -0.0577` | `alpha = 0.034` (shrank), `cov = 0.644`, **`w_polyA = +1.08 ± 0.19`**, `w_gc = -0.08`, `w_rot = -0.02` |

### 6.3 Paired Audit & Key Scientific Conclusions
- **147-bp nucleosome masking + Mirny multi-TF eviction DOES have a real effect on full 30,000-sequence human STARR-seq (`flat_nuc` vs `no_nuc`)**: with fixed human TF PFMs, adding a sequence-blind 147-bp nucleosome lowers validation BCE (`0.62231 → 0.62056`), lifts held-out test AUROC (`+0.00269`) and AUPRC (`+0.00243`), drives `alpha_nuc` up `3.1×` (`0.050 → 0.153`), and produces clear multi-TF eviction on active enhancers (`cov_nuc = 0.3755` on signal vs `0.4604` on shuffled, `Δcov = -0.0849`). Moreover, the per-TF sensitivity parameter `s_nuc` independently ranks canonical pioneer factors lowest (`PBX1 = 0.33–0.38`, `AR = 0.48–0.52`, `ELK1 = 0.48–0.57`, `SPI1/PU.1 = 0.57–0.61`) and non-pioneers highest (`SPDEF = 0.90–0.91`, `MEF2A = 0.88–0.89`, `CDX2 = 0.89`).
- **Intrinsic nucleosome sequence specificity (`spec_nuc` vs `flat_nuc`) is still statistically indistinguishable from zero on Sahu**: on `N_test = 6,032` (`B = 1,000` paired bootstrap), `spec_nuc - flat_nuc` gives `ΔAUROC = +0.00095 ± 0.00077` (`95% CI [-0.00048, +0.00241]`, `z = +1.22`), `ΔAUPRC = +0.00008 ± 0.00073` (`95% CI [-0.00136, +0.00145]`, `z = +0.05`), `Δtest_BCE = -0.00038 ± 0.00046` (`z = -0.84`), and prediction correlation `r = 0.99569`. Thus `~75%–97%` of the Sahu nucleosome gain comes from **sequence-blind 147-bp masking + collaborative TF eviction**, not intrinsic histone-DNA specificity.
- **Negative result on de-novo DREAM (`N = 5,197`, 3 seeds)**: even though model-free 147-bp GC + poly(dA:dT) explains `R² = 0.1653` and `spec_nuc` reliably learns positive poly(dA:dT) exclusion (`w_polyA = +1.08 ± 0.19` across all 3 seeds), 32 trainable 9-bp filters already absorb GC/poly-A directly, so adding nucleosome masking slightly hurts (`spec - no = -0.0132 ± 0.0128 R²`, `spec - flat = +0.0054 ± 0.0146 R²`) and `alpha_nuc` shrinks (`0.050 → 0.034`).

## 7. Literature Datasets & Two-Zone 36-bp Outer-Wrap Nucleosome Pilot

### 7.1 Suitable Public Literature Datasets Identified
1. **Agarwal et al. 2025 (*Nature*, Zenodo `10558183`, `Table S7` + `Table S9`)** — **`55,338` × 200-bp chromosomally integrated human cis-regulatory elements** (`HepG2`, `K562`, `WTC11`, 10 official chromosome-held-out folds). Variable length `200 bp > 147 bp` lets a full nucleosome position and unwrap inside real human chromatin rather than episomal plasmid.
2. **Rafi et al. 2025 (*Nature Biotechnology*, DREAM Zenodo `7395397`)** — **`71,103` high-depth (~100 cells/promoter, ~50× lower noise than `demo_train.txt`) yeast promoters**, including `6,349` random promoters, `964` native yeast promoters, `46,236` SNV pairs, and **`2,653` causal 1-bp tilings** (`polyA`, `polyA.RC`, `Skn7`, `Mot3`, `Ume6`, `Mga1`, `Azf1`).
3. **Additional reference datasets for future follow-ups**: Raveh-Sadka et al. 2012 (*Nat Genet*) / Sharon et al. 2012 (*Nat Biotechnol*) / Lubliner et al. 2015 (*Genome Res*) designed yeast poly(dA:dT)–TF libraries (`103–150 bp`); Zhu, Farnung, ..., Taipale 2018 (*Nature*, NCAP-SELEX) direct 147/200-bp nucleosome-bound TF end-binding vs. dyad maps; Chereji et al. 2018 (*Genome Biol*, `GSE97290`) & Oberbeckmann et al. 2021 (ODM-seq, `GSE141051`) chemical-cleavage yeast nucleosome dyad maps.

### 7.2 Model-Free 36-bp / 0–160 bp Spacing Findings
- **DREAM 71k causal 1-bp tiling (`2,653` paired insertions)**:
  - Non-AT yeast TFs (`Skn7`, `Mot3`, `Ume6`) show consistently larger causal activation inside `pos 0–29` (`d = 10–39 bp` from DREAM's built-in 5' `TTTTTTT` flank, e.g. `Skn7 +0.309/+0.149/+0.235`) and drop for `pos 30–75` (`+0.100/+0.136/+0.078/+0.092`).
  - `polyA` (`AAAAAAA`) vs `polyA.RC` (`TTTTTTT`) shows clear directional asymmetry: `polyA` is weak right next to the 5' `TTTTTTT` (`pos 10–19: +0.001 ± 0.033`) and jumps 3× at `pos 40–75` (`+0.322/+0.291/+0.270`), consistent with directional RSC remodeler displacement toward 5' of poly(dA).
- **Agarwal 2025 200-bp chromosomal human chromatin (`N = 55,338`, `d = 7..160 bp`)**:
  - `poly(A/T)_5+` ↔ TF spacing shows no uniform 36-bp step across the 3 cell lines (`[7–36] − [37–73]`: K562 `t = +0.92`, HepG2 `t = -0.53`, WTC11 `t = +0.24`), whereas **TF ↔ TF spacing** in K562 shows a steric-clash dip at `7–18 bp` (`-0.166 ± 0.058, t = -2.87`) rising into a peak at `19–36 bp` (`+0.100 ± 0.058`, contrast `t = +3.24`; HepG2 TF–TF also peaks at `19–36 bp`).

### 7.3 Two-Zone 36-bp Outer-Wrap Nucleosome Kernel (`nuc_two_zone=True, nuc_core_half_window=36`)
Added optional two-zone pooling to [`NucleosomeCompetitionField`](search_floor_models.py) (`+3` parameters: `raw_w_arm_evict`, `raw_w_arm_mask`, `w_polyA_arm`), splitting the 147-bp nucleosome into the tightly wrapped central **73-bp H3/H4 tetrasome core** (`|d| ≤ 36 bp`, weight `1.0`) and the more easily unwrapped **outer 37-bp H2A/H2B arms** (`36 < |d| ≤ 73 bp`, learnable weights `w_arm_evict, w_arm_mask ∈ (0, 1)` plus outer-arm poly(dA:dT) peel `w_polyA_arm`). Verified in [`test_two_zone_36bp_nucleosome`](test_search_floor_models.py) (`boxcar_limit_diff = 0.00e+00`, `RC_diff = 7.15e-07`).

### 7.4 Dual-System 4-Arm Pilot Results (`run_nucleosome_36bp_pilot.py`)

Full raw outputs: [`nucleosome_36bp_pilot_results.json`](nucleosome_36bp_pilot_results.json) and [`nucleosome_36bp_pilot.log`](nucleosome_36bp_pilot.log).

| Pilot Dataset | Arm | Params | Fit (s) | Primary Held-Out Metric | Zero-Shot / Cell-Line Breakdown | Learned Nucleosome State |
|---|---|---:|---:|---|---|---|
| **Pilot 1: Agarwal 2025 200-bp human lentiMPRA** (`4,000` train folds 1–7 / `1,500` val / `4,000` test folds 9–10, 48 fixed human PFMs, 8 ep) | `no_nuc` | 445 | 246.2 | `mean_r = 0.3815`, `R² = 0.1480` | `HepG2 0.4436 / K562 0.3092 / WTC11 0.3918` | — |
| | `flat_nuc` | 498 | 358.8 | `mean_r = 0.3850` (`+0.0034`, `z = +3.24`), `R² = 0.1507` | `0.4487 / 0.3103 / 0.3960` | `alpha = 0.083`, `cov = 0.476` |
| | `spec_nuc` | 501 | 336.9 | `mean_r = 0.3902` (`+0.0052` vs `flat`, `z = +2.26`), `R² = 0.1557` | `0.4565 / 0.3002 / 0.4140` | `alpha = 0.088`, `cov = 0.518`, `w(gc/pA/rot) = +1.78/+1.07/+1.18` |
| | **`two_zone_36bp`** | 504 | 362.1 | **`mean_r = 0.3941` (`+0.0038` vs `spec`, `z = +4.89`; `+0.0125` vs `no`, `z = +4.21`), `R² = 0.1589`** | **`0.4592 / 0.3039 / 0.4191`** (beats `spec_nuc` on all 3 cell lines) | `alpha = 0.096`, `cov = 0.549`, **`arm_evict = 0.380`, `arm_mask = 0.613`**, `w_pA_arm = -0.282` |
| **Pilot 2: DREAM 71k high-depth yeast** (`4,500` train / `850` val / `999` test random, 32 learned filters, real 100-bp flanks, 20 ep) | `no_nuc` | 3,721 | 191.0 | `rand_r = 0.7531`, `R² = 0.5672` | `native = 0.2733`, `tile(all/pA/TF) = 0.5078 / 0.4013 / 0.5356` | — |
| | `flat_nuc` | 3,756 | 312.2 | `rand_r = 0.7690`, `R² = 0.5911` (`z = +1.82`) | `native = 0.2946`, `tile = 0.5700` (`z = +6.65`) `/ 0.4573 / 0.5799` | `alpha = 0.031`, `cov = 0.615` |
| | `spec_nuc` | 3,759 | 307.9 | `rand_r = 0.7659`, `R² = 0.5836` (`z = +1.49`) | `native = 0.2923`, **`tile = 0.5827` (`z = +8.26`)** `/ 0.4413 /` **`0.6010`** | `alpha = 0.031`, `w(gc/pA/rot) = +1.44/+1.19/+0.93` |
| | **`two_zone_36bp`** | 3,762 | 317.7 | **`rand_r = 0.7737`, `R² = 0.5956`** (`+0.0205` vs `no`, `z = +2.54`; `+0.0077` vs `spec`, `z = +2.09`) | `native = 0.2804`, `tile = 0.5652` (`z = +6.30`) `/` **`0.4616`** (`z = +2.59`) `/ 0.5681` | `alpha = 0.032`, **`arm_evict = 0.570`, `arm_mask = 0.404`, `w_pA_arm = +1.515`** |

### 7.5 Key Pilot Takeaways
- **Both real chromosomal/high-depth systems independently learn softer outer 36-bp arms than the central 73-bp tetrasome core**: `w_arm_mask = 0.613` and `w_arm_evict = 0.380` on 200-bp human lentiMPRA; `w_arm_mask = 0.404`, `w_arm_evict = 0.570`, and strong outer-arm poly(dA:dT) peel `w_polyA_arm = +1.515` on high-depth DREAM yeast promoters.
- **On 200-bp human chromosomal chromatin (`L > 147 bp`), every biophysical layer stacks significantly**: `no_nuc (0.3815) → flat_nuc (0.3850, z = +3.24) → spec_nuc (0.3902, z = +2.26) → two_zone_36bp (0.3941, z = +4.89 over spec_nuc)`.
- **On high-depth (~100-cell) yeast DREAM, nucleosome physics produces a large zero-shot causal perturbation gain** (`tile_r = 0.5078 → 0.5652–0.5827`, `z = +6.30` to `+8.26`), with `two_zone_36bp` winning held-out random `R²` (`0.5956`, `z = +2.09` vs `spec_nuc`) and causal `polyA/T` tiling (`0.4616`), while `spec_nuc` remains strongest on non-polyA TF tiling (`0.6010`) — single-seed pilot caveat applies; multi-seed scaling on the full `55k` Agarwal library and `71k` DREAM test set is the natural next step.



