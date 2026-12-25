# `genint-PFMC2` -> Dilated CNN -> Attribution-to-PFMC2 v0.3 Recovery

Date: 2026-12-25  
Branch: `genint-pfmc2-cnn-recovery` (branched off `main@63122a7`)  
Structural prior: `jutaipal/TFin3D` (`pfmc2-steric-envelope@4105498`, Tier-1 human crystal `.pfmc2` records from `catalogue_v4`)  
Inspired by: [`jutaipal/genint`](https://github.com/jutaipal/genint) (`genint-PWM`)

## 1. Hypothesis & Experimental Design

Can a standard sequence-to-activity CNN — trained **solely** on `(DNA sequence -> scalar activity)` with **zero motif priors and zero 3D structural inputs** — learn 3D B-DNA steric hindrance and grazing cooperativity well enough that **both the 1D motifs (PFMC2 Rows 1–4) and the 3D cylindrical protein coordinates (PFMC2 Row 17 + Row 24 effective steric envelope)** can be recovered back into valid `.pfmc2` v0.3 files purely from the trained CNN's attributions and perturbations?

### Generative Model (`genint-PFMC2`, [`genint_pfmc2.py`](genint_pfmc2.py))
- **Panel:** 8 non-palindromic, zero-cross-reactivity Tier-1 human crystal `.pfmc2` motifs from `TFin3D` spanning 8 structural families, full `56°–350°` azimuth coverage, asymmetric `pfm_position` (`1.59–9.13`), and `r_A` (`8.87–18.69 Å`):
  - **4 Anchors (known `TFin3D` beacons):** `ZBTB20` (`9JZT`, `56.0°`), `FOXC2` (`6AKO`, `150.9°`), `RARA` (`6XWG`, `233.1°`), `SPI1` (`8E3K`, `350.0°`).
  - **4 Hidden Targets (3D poses completely hidden during recovery):** `GATA3` (`4HCA`, `84.9°`), `PBX1` (`1B72`, `219.8°`), `BARHL2` (`8PM5`, `247.3°`), `MAFG` (`7X5E`, `265.0°`).
- **Probabilistic planting (`genint`-style):** Adaptive background threshold calibration (`calibrate_thresholds`) + Bayesian product-of-PWMs multinomial planting across 80 bp sequences (`10%` background, `20%` single-site, `55%` pairwise stratified over edge-to-edge gap `[-2, +11]` bp across all 4 orientations `++`, `+-`, `-+`, `--` plus far controls `16–28` bp, `15%` 3-motif sequences).
- **Exact 3D Boltzmann readout (`3d_steric`):** Exact $2^K$ grand-canonical partition function over active sites using `TFin3D/pfmc2/steric_kernel.py` (`rg_scale = 1.50`, ~16–18 Å full-domain/`r90` effective radius, `j_clash = 12.0`, `j_coop = 1.6`, `coop_readout = 0.55`, Gaussian readout noise `sigma = 0.02`).
- **Matched negative control (`additive`):** Identical sequence distribution, motif thresholds, and CNN hyperparameters, but `C = 0, G = 0` (zero inter-site 3D interaction).

### Black-Box Sequence CNN ([`train_cnn.py`](train_cnn.py))
- Reverse-complement-averaged dilated residual CNN (`48` channels, `conv1 k=15`, 4 dilated residual blocks `d = 1, 2, 4, 8`, `k = 5`, receptive field `> 60 bp`, `146,185` parameters).
- Trained for `24` epochs (`AdamW`, `lr = 3e-3`, cosine schedule) on `18,000` train / `2,000` val / `2,000` test sequences (`seed = 42`, ~8.2 min on 4-core CPU).

---

## 2. Demonstrated Results

### A. Sequence & 1-bp Variant-Effect (VEP) Performance

| Dataset mode | Train time (4-core CPU) | Test Pearson $r$ | Test $R^2$ | Test RMSE | 1-bp VEP Pearson $r$ | Neutral-flank FP MAE |
|---|---:|---:|---:|---:|---:|---:|
| `3d_steric` | `493.8 s` | `0.9721` | `0.9450` | `0.1769` | `0.9233` | `0.0270` |
| `additive` (neg. control) | `492.0 s` | `0.9894` | `0.9787` | `0.1021` | `0.9519` | `0.0170` |

### B. Stage 1 — De Novo PFM Recovery (Rows 1–4) from 1st-Order CNN Attributions + 1-bp ISM

On the `3d_steric` CNN (`800` held-out test sequences, `4.9 s`), gradient×input seqlet clustering + 1-bp ISM calibration recovered **`8/8` (`100%`) motifs de novo** with mean PFM Pearson correlation **`0.9616`** (IC-weighted cosine **`0.9759–0.9995`**):

| TF | True consensus | Recovered consensus | PFM corr | IC cosine | Shift (bp) | RC | Seqlets |
|---|---|---|---:|---:|---:|---:|---:|
| `ZBTB20_ID-3922` | `TTAATGTATAGA` | `CTATACATT` | `0.9782` | `0.9948` | `2` | `1` | `115` |
| `GATA3_ID-3823` | `AGATAAGATCT` | `GATAAGATC` | `0.9748` | `0.9995` | `1` | `0` | `82` |
| `FOXC2_ID-0407` | `GTAAATAAACA` | `TAAATAAACAAACA` | `0.9637` | `0.9759` | `1` | `0` | `51` |
| `PBX1_ID-3090` | `TTGATTGACA` | `TGTCAATCA` | `0.9841` | `0.9909` | `1` | `1` | `126` |
| `RARA_ID-3538` | `AAAGGTCACG` | `CGTGACCTT` | `0.9824` | `0.9973` | `1` | `1` | `155` |
| `BARHL2_ID-2788` | `CTAAACGGT` | `ACCGTTTA` | `0.9679` | `0.9909` | `1` | `1` | `129` |
| `MAFG_ID-3266` | `TGCTGACGTG` | `TACGTCAGCA` | `0.9924` | `0.9973` | `0` | `1` | `103` |
| `SPI1_ID-0123` | `AAAAAGCGGAAGTA` | `TACTTCCGCT` | `0.8490` | `0.9981` | `4` | `1` | `28` |

### C. Stage 2 & 3 — 3D Geometry Recovery (Row 17 & Row 24) from 2nd-Order CNN Epistasis

| Regime | CNN mode | Epistasis RMS | 3D Fit $r$ | Gate (`fit_r >= 0.50`) | Hidden TFs | `pfm_position` MAE (bp) | `phi_deg` MAE (°) | `phi_deg` Median (°) | `r_A` MAE (Å) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **End-to-End De-Novo CNN → PFMC2** (50% anchors) | `3d_steric` | `0.2008` | **`0.8267`** | **PASS** | `4` | **`0.315`** | **`12.48°`** | **`11.35°`** | **`1.61`** |
| Oracle-PFM + 50% anchors | `3d_steric` | `0.1729` | `0.8482` | **PASS** | `4` | `0.141` | `16.95°` | `17.60°` | `1.46` |
| Oracle-PFM + **1 anchor only** (7/8 hidden) | `3d_steric` | `0.1729` | `0.8102` | **PASS** | `7` | `0.600` | `36.27°` | `27.16°` | `2.21` |
| **Negative control** (50% anchors) | `additive` | `0.0566` | `0.1048` | **REJECT (`ND`)** | `4` | `ND` *(ungated: `3.31`)* | `ND` *(ungated: `84.7°`)* | `ND` | `ND` |
| **Negative control** (1 anchor) | `additive` | `0.0566` | `0.0906` | **REJECT (`ND`)** | `7` | `ND` *(ungated: `2.29`)* | `ND` *(ungated: `91.8°`)* | `ND` | `ND` |

*(Random uniform guess on `0–360°` has expected circular MAE `90.0°`. End-to-end de novo CNN recovery reduces angular error by **`86.1%`** with **0/4 `180°`-flip errors**.)*

#### Per-TF End-to-End De-Novo Recovery (Hidden Targets, Transformed to Ground-Truth PFM Frame)

| Hidden TF | True `pos` | Rec `pos` | `|Δpos|` (bp) | True `phi` (°) | Rec `phi` (°) | `|Δphi|` (°) | True `r_A` (Å) | Rec `r_A` (Å) | `|Δr|` (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GATA3_ID-3823` | `1.594` | `2.037` | `0.443` | `84.87` | `88.50` | **`3.64`** | `9.60` | `8.87` | `0.74` |
| `PBX1_ID-3090` | `4.145` | `3.815` | `0.330` | `219.84` | `205.33` | `14.50` | `12.59` | `10.66` | `1.93` |
| `BARHL2_ID-2788` | `4.476` | `4.132` | `0.344` | `247.26` | `223.69` | `23.57` | `11.34` | `9.19` | `2.14` |
| `MAFG_ID-3266` | `6.476` | `6.620` | `0.144` | `264.99` | `256.80` | **`8.20`** | `18.69` | `17.08` | `1.61` |

### D. Downstream Validation of Serialized `.pfmc2` v0.3 Files (`evidence_flag = 4`)
- All `8/8` recovered `.pfmc2` v0.3 files in [`runs/pilot_3d/recovered_pfmc2/`](runs/pilot_3d/recovered_pfmc2/) carry Row 21 version `0.3`, `evidence_flag = 4` (for hidden recovered TFs), Rows 5–16 strictly `ND`, Row 17 recovered cylindrical COM, and Row 24 effective steric envelope, and parse cleanly via `TFin3D/pfmc2/steric_kernel.py`.
- Across all `3,728` non-overlapping hidden-involving `(m1, s1, m2, s2, dp)` placements, the steric clash kernel built from the CNN-recovered `.pfmc2` files matches the true `TFin3D` steric clash kernel with **`AUROC = 0.9978`**, **Accuracy = `98.98%`**, and **Pearson $r = 0.9781$**.

---

## 3. Negative Findings, Diagnostics & Limitations

1. **Pre-fit epistasis RMS alone is insufficient against CNN approximation noise:** On the matched `additive` negative-control CNN, residual neural approximation noise produced `epistasis_rms = 0.0566` and `orient_asym = 0.0481` (barely passing an initial `>= 0.05 / >= 0.03` pre-fit filter), which yielded random angles (`MAE = 84.7°`, `fit_r = 0.1048`). Adding the **post-fit 3D structural coherence gate (`fit_r >= 0.50`)** cleanly separated true 3D syntax (`fit_r = 0.810–0.848`) from additive approximation noise (`fit_r = 0.091–0.105`) and rejected both additive runs to `ND`.
2. **Small-radius lever-arm vulnerability in 1-anchor mode:** When `7/8` TFs were hidden simultaneously (`SPI1` sole anchor), `6/7` TFs recovered in the right helical quadrant (`1.46°–37.33°`), while `ZBTB20` — which sits closest to the helical axis (`r_A = 8.87 Å`) and therefore has the smallest azimuthal lever arm `r_A · Δφ` — fell into a local minimum (`err = 125.1°`).
3. **De novo seqlet recall sensitivity (`6/8` on additive vs. `8/8` on 3D):** The lightweight greedy seqlet clusterer missed 2 motifs (`ZBTB20`, `MAFG`) on `pilot_additive` under the fixed 900-seqlet cap; a production implementation should use full TF-MoDISco-lite or larger seqlet budgets.
4. **Track-1 synthetic scope (Track 2 pending):** This pilot proves **identifiability and end-to-end recoverability** on a controlled `genint-PFMC2` simulator with dense edge-gap coverage and `rg_scale = 1.50` (~16–18 Å full-domain radius). Real biological sequence CNNs (e.g., ChromBPNet/BPNet/Malinois) face sparser natural motif co-occurrence, DNA bending, obligate heterodimers, nucleosome cooperativity, and assay non-linearity; testing this pipeline on real biological CNNs against held-out `TFin3D` crystal structures remains Track 2 future work.

## 4. Verification & Reproducibility

- Unit tests: `python3 -m unittest genint_pfmc2/test_genint_pfmc2.py -v` → **`4/4 OK`** (exact Boltzmann steric exclusion vs. additive, noiseless PyTorch-to-TFin3D equivalence & pose inversion, v0.3 `evidence_flag = 4` round-trip parsing, and incoherent noise rejection to `ND`).
- Raw artifacts committed under `genint_pfmc2/runs/pilot_3d/`, `genint_pfmc2/runs/pilot_additive/`, and `genint_pfmc2/runs/pilot_admc2/` (`panel_metadata.json`, `sample_genint_pfmc2.tsv`, `train_summary.json`, `recovery_summary.json`, `admc2_summary.json`, `recovered_pfmc2/*.pfmc2`, and `recovered_admc2/*.admc2`; large `.pt` checkpoints excluded).

---

## 5. ADMC2 (PFMC2 v0.4, 44 Rows): Denoised Adjacent-Dinucleotide Extension ([`admc2_pilot.py`](admc2_pilot.py))

Format implemented in `jutaipal/TFin3D` (`pfmc2-steric-envelope@e81dfa6`, `pfmc2/admc2.py`): Rows 1–27 stay identical to `.pfmc2` v0.3 (Row 21 version `0.4`), Row 28 records per-step mutual information `MI_j` in bits (`0.0` when replaced by mononucleotide product), and Rows 29–44 store the full `16 × (W - 1)` adjacent-dinucleotide matrix (`AA..TT`, `first_base * 4 + second_base`). Non-significant steps are replaced by exact $P_j(a)\,P_{j+1}(b)$ (`PMI = 0`); significant steps use mononucleotide-product Dirichlet shrinkage preserving exact marginals.

We planted **6 true adjacent-dinucleotide couplings** across 4 of the 8 `TFin3D` motifs (`GATA3`, `FOXC2`, `PBX1`, `MAFG`), leaving **73/79 steps** (and 4/8 TFs completely) strictly independent mononucleotide (`MI = 0`).

### A. Finite-Sample HT-SELEX Count Overfitting Benchmark (Held-Out Log2-Likelihood, Bits/Site)

| Training sites / motif | Step sensitivity (`n=6`) | Step specificity (`n=73`) | Mono `.pfmc2` LL | Unfiltered dense `.adm` LL | **Denoised `.admc2` LL** | Gain vs. Mono | Gain vs. Dense ADM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `N = 150` | **`1.000`** (`6/6`) | **`1.000`** (`73/73`) | `-10.590` | `-10.387` | **`-10.030`** | **`+0.560`** | **`+0.357`** |
| `N = 400` | **`1.000`** (`6/6`) | **`1.000`** (`73/73`) | `-10.422` | `-9.940` | **`-9.806`** | **`+0.615`** | **`+0.134`** |
| `N = 1000` | **`1.000`** (`6/6`) | **`1.000`** (`73/73`) | `-10.452` | `-9.873` | **`-9.824`** | **`+0.628`** | **`+0.049`** |

### B. End-to-End `genint-ADMC2` → Black-Box CNN (`16,000` Seqs, `test r = 0.9661`) → 44-Row `.admc2` Recovery

- **Adjacent 2-bp double-mutant ISM step detection — matched same-CNN ablation (`raw occupancy` vs. `ProBound free-energy Boltzmann link`):**
  - *Attribution:* The forward Boltzmann free-energy parameterization ($\hat{y}(a,b) = y_0 + A\,\sigma(\mu + u_a + v_b + \delta_{a,b})$ with L2-regularized zero-sum interaction energy $\delta_{a,b}$) directly adapts ProBound's additive-plus-dinucleotide free-energy modeling and regularization framework (**Rube et al., *Nature Biotechnology* 40(10), 1520–1527, 2022**, DOI `10.1038/s41587-022-01307-0`, PMID `35606422`; **PyProBound: Li, Melo & Bussemaker, *Genome Biology* 25(1), 284, 2024**, DOI `10.1186/s13059-024-03424-2`).
  - *Exact Boltzmann oracle (`n = 79` steps: `6` coupled, `73` independent):* Raw occupancy ISM suffered **`10/73` FPs** (`specificity = 0.863`, `coupled_tfs r = 0.9470`, `mono_only r = 0.9953`) purely from sigmoid saturation curvature; **ProBound Boltzmann ISM (`l2 = 0.01, beta = 1.5`)** achieved **`0/73` FPs** (`sensitivity = 1.000`, `specificity = 1.000`, `coupled_tfs r = 0.9926`, `mono_only r = 1.0000`).
  - *Matched same-CNN ablation (`14,000` seqs, `40` ch, `20` epochs, `test r = 0.9694`, `test R² = 0.9395`, artifact [`runs/pilot_admc2/probound_boltzmann_ism_ablation.json`](runs/pilot_admc2/probound_boltzmann_ism_ablation.json)):*
    - **Raw occupancy 2-bp ISM (`7.38 s` total):** `TP = 6/6`, **`FP = 14/73`** (`specificity = 0.8082`, `AUROC = 1.0000`), `coupled_tfs` denoised `.admc2` `r = 0.9393` (dense `.adm` `0.9236`, mono `.pfmc2` `0.6550`), `mono_only` `r = 0.9963`.
    - **ProBound Boltzmann free-energy 2-bp ISM (`5.88 s` total, zero extra CNN passes):** `TP = 6/6`, **`FP = 5/73` (`−64.3%` FPs; `specificity = 0.9315`, `AUROC = 1.0000`)**, **`coupled_tfs` denoised `.admc2` `r = 0.9828`** (`+0.0435`, eliminating `71.7%` of remaining error; dense `.adm` `0.9723`), **`mono_only` `r = 0.9986`**. All `6/6` true steps showed `max_occ_resid = 0.337–0.486` (`MI = 0.648–0.896 bits`, `z = 17.5–59.3`) vs. `0.065–0.133` (`z = 4.4–8.5`) on the 5 borderline FPs.
- **3D pose recovery & 44-row `.admc2` verification (`16k` CNN `runs/pilot_admc2/admc2_summary.json`):** Hidden-TF 3D inversion passed coherence (`fit_r = 0.6586`, `0/4` `180°` flips, `mae_pos = 0.823 bp`, `mae_phi = 41.72°`, `mae_r = 1.76 Å`; noisier than `pilot_3d`'s `12.48°` because the same `16k` sample budget simultaneously learns 6 non-linear dinucleotide steps and 3D spacing syntax). All `8/8` serialized 44-row `.admc2` files in [`runs/pilot_admc2/recovered_admc2/`](runs/pilot_admc2/recovered_admc2/) parsed cleanly via `TFin3D/pfmc2/steric_kernel.py`.

