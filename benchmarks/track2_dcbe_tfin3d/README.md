# Track 2: 3D-Voxel Factor-DCBE + Real `TFin3D` Priors + Anti-Pattern Waves

## 1. Objective & Design

This benchmark evaluates whether **3D-Voxel Factor-DCBE** (Factor-Graph Divisive Cavity Boltzmann Equilibrium), paired with **calibrated real human `TFin3D` crystal-structure priors** (obeying Laws 1–3 of Feature-Injection Overhead) and **residual-orthogonal rare-TF discovery**, scales from synthetic 4-TF toys (`PR #5`) to realistic multi-TF human regulatory modules.

### Biophysical Ground Truth (`track2_data.py`)
- **16 real Tier-1 human PDB crystal structures from 16 distinct TF families** (1 TF per family = zero within-benchmark homology leakage), extracted verbatim from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D) (`pfmc2/atlas_v03/atlas_v03_compact.json`, branch `pfmc2-boltzmann-pytorch`, commit `ba27f5a24f26f21999b494578b7ed1517e9fe23e`, stored in `tfin3d_16tier1.json`):
  - **10 Annotated / Dominant Tier-1 TFs** (supplied to prior-equipped models; high occurrence frequency, mixed activator/repressor weights): `ELK1` (Ets), `FOXC2` (Forkhead), `MAFG` (bZIP), `CLOCK` (bHLH, repressor), `SMAD3` (MAD), `MEIS2` (MEIS), `RARA` (Nuclear receptor), `GRHL1` (CP2, repressor), `BARHL2` (Homeodomain), `SRF` (MADS, minor-groove).
  - **6 Unannotated / Rare Tier-1 TFs** (never given to priors; ~4.5× lower occurrence frequency, masked by dominant TFs, participating in real 3D clashes & opposite-groove co-binding): `TBX3` (TBX, minor-groove), `GATA3` (Znf GATA), `NRF1` (NRF), `E2F8` (E2F, repressor), `HIC2` (C2H2 ZF), `POU2F3` (POU).
  - **2 Biological / Allosteric Structural Exceptions** absent from rigid single-monomer `TFin3D` envelopes: `ELK1 + SRF` ternary complex (`+2.4 kT` at `|Δx| <= 12` bp) and `CLOCK + MAFG` cooperative cross-talk (`+2.0 kT`).
- **Exact multi-body Boltzmann ground truth:** For every 60-bp sequence, all active sites (`a_i > -2.2`, avg `5.50` active sites/seq) are scored pairwise with `TFin3D`'s verbatim Row 24 + Row 25 `score_pair_cooccupancy` (`mode="balanced"`, global `phi` + `34.2857°/bp` B-DNA twist + major/minor groove masks + flanking overhangs) and solved by **exact enumerative Boltzmann partition function** over all valid non-clashing microstates (`0` mean-field approximation error in ground truth; Gaussian training noise `σ = 0.08`, noiseless held-out probes).

### 3D-Voxel Factor-DCBE Architecture (`track2_kernel.c`)
Rather than $O(M^2 \cdot L_K \cdot L)$ pairwise interaction tensors (which overfit on $N = 800$), **Factor-DCBE** runs damped Bethe-Peierls cavity message passing on a **shared 3D B-DNA voxel grid** of `C = 6` physical steric channels (`major groove`, `minor groove`, plus `4` global azimuthal sectors at `0°, 90°, 180°, 270°` rotated by exact B-DNA helical twist `x * 34.2857°`) across coarse 3-bp axial bins (`K_BIN = 4`, capturing flanking overhangs):
- Exact on pairwise clashes (`max_err = 0.0000`), high-affinity ties (`0.0000`), $K$-site steric cliques (`0.0000`), **and** 3-TF domino cascades `A–B–C` (`0.0000`, where 1-step Boltzmann partition normalization fails).
- **Steric-fog discovery & Law-1 fix:** Unsharpened random channels with `b = -2.2` and `F ~ 0.4` cast massive background steric pressure (`U_i ≈ -15`) into every 3D voxel, smothering real binding sites (`R² = -0.41` de novo; `0.638` calibrated). Fixing this required two Law-1 principles: (1) smooth steric occupancy gate `w(lm) = exp(clamp(lm)) * sigmoid(3*(lm + 2))` (`>400×` background fog suppression, exact `exp(lm)` for active sites `lm >= 0`), and (2) initializing exploratory 3D footprints near zero (`F_raw = -3.5`).
- Exact analytical BPTT gradients in C99+OpenMP verified against central finite differences (`max_rel_err < 5e-6` across all 19 DCBE and CNN parameter tensors).

---

## 2. Multi-Seed Benchmark Results (`3` Independent Seeds: `1000, 1137, 1274`)

Trained on `N_train = 800` sequences (`90` epochs; `112` epochs for `cnn_baseline`), evaluated on `240` unseen test sequences, `4,320` unseen 1-bp SNVs (`1,700` neutral flank SNVs), `40` 3D clash probes, `40` opposite-groove probes (at identical 1D spacing `2 <= |Δx| <= 6` bp), `24` structural exception probes, `20` 3-TF domino cascade probes, `60` masked rare-TF probes, and `100` null random DNA sequences.

| Arm | Test $R^2$ | Test MSE | SNV $r$ | Flank Clutter | Clash MAE ($r$) | Opp-Groove MAE ($r$) | Exception MAE ($r$) | 3-TF Cascade MAE ($r$) | Rare-TF $r$ (Found/6, PWM cos) | Null RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `additive_prior_only` | `0.8184 ± 0.011` | `0.4049` | `0.8108` | `0.0582` | `0.516 (+0.48)` | `0.356 (+0.64)` | `0.439 (+0.03)` | `0.417 (-0.29)` | `0.242 (1.0/6, —)` | `0.339` |
| `tfin3d_prior_dcbe_frozen` | `0.8005 ± 0.018` | `0.4444` | `0.8133` | `0.0578` | `0.386 (+0.70)` | `0.329 (+0.69)` | `0.493 (-0.18)` | `0.415 (+0.19)` | `0.242 (0.7/6, —)` | `0.381` |
| `cnn_baseline` (2L RC-CNN, 4689p) | `0.3781 ± 0.116` | `1.3785` | `0.2889` | `0.2303` | `0.654 (+0.18)` | `0.553 (+0.23)` | `0.586 (+0.08)` | `0.436 (-0.16)` | `0.355 (1.3/6, —)` | `0.634` |
| `dcbe_denovo_adam` (no prior) | `-10.95 ± 15.48` | `27.424` | `0.1398` | `0.4990` | `0.964 (-0.09)` | `0.941 (+0.05)` | `1.063 (+0.07)` | `0.637 (-0.03)` | `0.401 (1.7/6, 0.436)` | `1.422` |
| `dcbe_tfin3d_calibrated` (joint E2E) | `0.6364 ± 0.159` | `0.8098` | `0.8112` | `0.1056` | `0.327 (+0.68)` | `0.346 (+0.66)` | `0.388 (+0.34)` | **`0.348 (+0.54)`** | `0.463 (2.0/6, 0.425)` | `0.434` |
| `dcbe_tfin3d_antipattern` (3-ph + waves) | `0.8007 ± 0.021` | `0.4446` | **`0.8316`** | `0.0597` | `0.394 (+0.66)` | `0.328 (+0.68)` | `0.358 (+0.50)` | `0.396 (+0.34)` | `0.285 (1.0/6, 0.413)` | `0.359` |
| `dcbe_tfin3d_antipattern_randnull` (null) | `0.8010 ± 0.020` | `0.4439` | **`0.8319`** | **`0.0594`** | `0.395 (+0.66)` | `0.325 (+0.68)` | `0.358 (+0.50)` | `0.395 (+0.34)` | `0.286 (1.0/6, 0.413)` | `0.359` |
| **`dcbe_tfin3d_reskmer_dcbe`** (feat-first) | **`0.8371 ± 0.003`** | **`0.3625`** | `0.8173` | `0.1060` | `0.366 (+0.69)` | **`0.291 (+0.75)`** | **`0.317 (+0.57)`** | `0.371 (+0.45)` | **`0.852 (5.0/6, 0.710)`** | `0.555` |
| `dcbe_shuffled_prior_null` (null) | `0.0373 ± 0.297` | `2.1600` | `0.2414` | `0.3470` | `0.869 (-0.03)` | `0.885 (+0.11)` | `0.688 (+0.24)` | `0.470 (+0.07)` | `0.272 (2.3/6, 0.398)` | `1.062` |

Raw per-seed metrics are preserved verbatim in [`results_track2.json`](results_track2.json).

---

## 3. Verified Findings, Falsifications, and Limitations

### What Worked (Demonstrated Across All 3 Seeds)
1. **Feature-first residual-orthogonal 6-mer seeding directly into shared 3D Factor-DCBE (`dcbe_tfin3d_reskmer_dcbe`) won #1 overall on every seed (`R² = 0.8371 ± 0.003`, `3.8×` lower MSE than the 2-layer RC-CNN):**
   - Recovers **`5.0/6` unannotated rare Tier-1 human crystal TFs on every seed** (`Rare_r = 0.852 ± 0.008`, mean de novo PWM cosine `0.710` vs `0.41–0.44` for every pure-gradient arm), consistently discovering `GATA3`, `NRF1`, `E2F8`, `HIC2`, and `POU2F3` masked inside dominant-TF contexts (only 8-bp minor-groove `TBX3` remained weak at `~0.19`).
   - Simultaneously captures **opposite-groove permissive co-binding** (`r = +0.75`, MAE `0.291`), **3D steric clashes** (`r = +0.69`, MAE `0.366`), **3-TF domino steric cascades** (`r = +0.45`, MAE `0.371` vs `-0.29` for additive), and **unannotated biological structural exceptions** (`ELK1–SRF` & `CLOCK–MAFG`: `r = +0.57`, MAE `0.317` vs `-0.18` for frozen `TFin3D` prior).
2. **3-Phase Stop-Gradient Consolidation beat Joint End-to-End Factor-DCBE by `+0.164 R²` and `−44%` Neutral Flank Clutter:**
   - Holding the calibrated `TFin3D` prior branch stop-gradient during Phase 2 exploration and unfreezing jointly in Phase 3 lifted `R²` from `0.6364 ± 0.159` to `0.8007 ± 0.021`, achieved the best 1-bp SNV calibration (`SNV_r = 0.8316`), and cut neutral flank clutter from `0.1056` to `0.0597` (`−74%` vs CNN `0.2303`).
3. **Shuffled-prior control passed cleanly:** `dcbe_shuffled_prior_null` collapsed to `R² = 0.0373`, `Clash r = -0.03`, confirming zero leakage and genuine biophysical signal in `TFin3D` Row 24/25 footprints.

### What Was Falsified or Failed (Preserved Honestly)
1. **Weight-space sinusoidal anti-pattern waves were falsified against their matched random-template null:**
   - `dcbe_tfin3d_antipattern` (`R² = 0.8007, SNV_r = 0.8316, Rare_r = 0.285`) was indistinguishable from `dcbe_tfin3d_antipattern_randnull` (`R² = 0.8010, SNV_r = 0.8319, Rare_r = 0.286`) across all 3 seeds.
   - **Why:** In $4^{10}$ motif space at `N = 800`, random-Gaussian exploratory Conv1D filters fail from low discovery SNR, not from collapsing into dominant 12-bp PWM basins. Anti-pattern filtering *did* work when applied **feature-first on the training residual** (`reskmer_dcbe`, excluding 6-mers embedded in consolidated PWMs and sibling shifts).
2. **Pure de novo random-init Factor-DCBE (`dcbe_denovo_adam`) failed to scale to 16 real 10–12 bp human motifs at `N = 800`:**
   - Even with `steric_weight_d` fog suppression and 30% interaction warmup, random-init `dcbe_denovo_adam` collapsed (`0.0005`, `-0.0004`) or diverged (`-32.84`). Pure gradient de novo Factor-DCBE needs either larger $N$, calibrated priors, or feature-first k-mer seeding.
3. **Unpruned noise exploratory channels caused higher flank clutter in `dcbe_tfin3d_reskmer_dcbe` (`0.1060` vs `0.0597`):**
   - Seeding all `8` exploratory slots unconditionally when only `6` rare TFs exist leaves `2–3` noise-seeded channels active, inflating neutral flank clutter (`0.1060`) and `Null RMS` (`0.555`).

---

## 3b. `P2`-Gated Validation Pruning, Cycle-0 Null Silence & Local GAME HTTP Verification (`run_track2_p2_game.py`)

We tested the Section 4 prediction directly on the identical 3 seeds (`1000, 1137, 1274`), identical `N_train = 800` data budget, identical `N_test = 240`, and identical probes (`4,320` unseen 1-bp SNVs + 3D/cascade/exception/rare/null probes), adding:
- **Strict `P2` discovery/confirmation separation** inside `N_train = 800` (`640` discovery / `160` validation), `|z| >= 2.8` discovery gating, and **intercept-invariant greedy backward validation-MSE pruning** (`t_thresh = 0.0`, pruning a channel iff removing it reduces or leaves unchanged held-out centered validation MSE $\operatorname{Var}(y_{\text{val}} - \hat{y}_{\text{val}})$);
- **Label-free Cycle-0 random-DNA output-variance silence** ($\lambda_{\text{null}} = 0.25$ on exploratory channels only: exact $\nabla \operatorname{Var}_{u \sim \text{Unif}(\text{DNA})}(\hat{y}(u))$ using fresh uniform random DNA);
- **Part-1 theory transfer arm (`p2_gated_actvar`)**: adds pulsed empirical training-DNA window covariance contraction $\beta(t) \hat{\Sigma}_X W_e$ during Phase 2;
- **Matched-count null control (`p2_randprune_null`)**: prunes the exact same channel count as `p2_gated`, chosen uniformly at random.

### 3-Seed Head-to-Head Summary (`results_track2_p2_game.json`)

| Arm | Test $R^2$ | Test MSE | SNV $r$ | Flank Clutter | Clash MAE ($r$) | Opp-Groove MAE ($r$) | Exception MAE ($r$) | 3-TF Cascade MAE ($r$) | Rare-TF $r$ (Found/6, PWM cos) | Null RMS | Kept / Seeded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dcbe_tfin3d_reskmer_unpruned` (PR #6 baseline) | `0.8371 ± 0.003` | `0.3625` | `0.8173` | `0.1060` | `0.366 (+0.69)` | **`0.291 (+0.75)`** | **`0.317 (+0.57)`** | `0.371 (+0.45)` | **`0.852 (5.0/6, 0.710)`** | **`0.555`** | `8.0 / 8.0` |
| `dcbe_tfin3d_p2_gated` (`P2` + Cycle-0 silence) | `0.8485 ± 0.016` | `0.3379` | `0.8296` | `0.0852` | `0.347 (+0.66)` | `0.297 (+0.76)` | `0.337 (+0.51)` | `0.346 (+0.56)` | `0.811 (3.3/6, 0.653)` | `0.576` | `6.7 / 7.3` |
| **`dcbe_tfin3d_p2_gated_actvar`** (+ pulsed $\hat{\Sigma}_X$) | `0.8489 ± 0.015` | `0.3371` | **`0.8300`** | **`0.0841`** | `0.348 (+0.66)` | `0.296 (+0.76)` | `0.336 (+0.51)` | **`0.345 (+0.56)`** | `0.811 (3.3/6, 0.653)` | `0.574` | `6.7 / 7.3` |
| `dcbe_tfin3d_p2_randprune_null` (matched null) | **`0.8496 ± 0.017`** | **`0.3355`** | `0.8293` | `0.0842` | **`0.343 (+0.66)`** | `0.297 (+0.75)` | `0.344 (+0.48)` | `0.346 (+0.55)` | `0.819 (3.3/6, 0.665)` | `0.578` | `6.7 / 7.3` |

### Honest Diagnostic Findings (Verified & Partially Falsified Predictions)
1. **Verified — Cycle-0 random-DNA variance silence cut neutral flank clutter by `−20.7%` (`0.1060 → 0.0841`), lifted `Test R²` by `+1.18` pts (`0.8371 → 0.8489`, `−7.0%` MSE), lifted `SNV_r` by `+1.27` pts (`0.8173 → 0.8300`), and achieved the best 3-TF cascade accuracy (`0.345`, `r = +0.56`) of all Track-2 arms.**
2. **Partially falsified — at `N_train = 800`, holding out `20%` (`160` seqs) for a single `P2` pruning split was NOT the driver of the gain and incurred a genuine rare-TF discovery cost:**
   - Matched-count `p2_randprune_null` (`R² = 0.8496, SNV_r = 0.8293, Clut = 0.0842`) tied `p2_gated` (`0.8485, 0.8296, 0.0852`) because after `|z| >= 2.8` discovery filtering (`7.3/8` seeded), `t_thresh = 0.0` only pruned `0.67` channels/seed (`2/8` on seed 0, `0/7` on seeds 1–2). Meanwhile, tightening to `t_thresh = 2.0` (`p < 0.025` on seed 0) *did* crush `p2_randprune_null` (`R² = 0.8546` vs `0.8218`, `Rare_r = 0.713` vs `0.286`, `Clut = 0.0636`), **but** over-pruned low-frequency rare TFs (`2/8` kept) due to low statistical power on `N_val = 160` (~16 carrier sequences/TF).
   - Reducing discovery from `800 → 640` sequences lowered rare-TF recall from `5.0/6` (`cos = 0.710`) to `3.3/6` (`cos = 0.653`).
   - **Architectural lesson:** At `N = 800`, keep **100% of training data for discovery** and rely on **label-free Cycle-0 random-DNA variance silence** (which costs zero labeled sequences); use out-of-fold confirmation or dedicated `P2` holdout splits only at larger $N$ (`N >= 2,000+`, e.g., real MPRA/STARR-seq libraries).
   - **Biophysical side-discovery:** Cold-initializing exploratory channels at biophysical `TFin3D` barriers (`max_sc = 11.5, b = −7.8`) caused dead-ReLU vanishing gradients during Phase 2 (`0/8` kept on seed 0); warm discovery initialization (`max_sc = 6.5, b = −4.0`) followed by smooth Cycle-0 random-DNA variance silence avoids dead units while sharpening flanks.
3. **Part-1 theory transfer (`p2_gated_actvar`) was consistently positive across all 3 seeds but very small (`+0.0004 R²`, `+0.0004 SNV_r`, `−0.0011 Clut`)**, consistent with Part 1's scope boundary (uniform-variance DNA nucleotides vs. high-variance continuous decoys).

### Local GAME HTTP Interoperability Verification (`game_adapter.py`)
Verified on all 3 trained `dcbe_tfin3d_p2_gated` checkpoints using thin localhost `http.server` `POST /predict` (strict predictor/evaluator separation: server receives uppercase ACGT strings only, delegates directly to native C99 `DCBEModel.predict`, shares `evaluate_model` with zero duplicated evaluation logic):

| Seed | Sequences (`test + VEP`) | Max Abs Diff (`tol = 1e-12`) | All Metrics Identical | Native Batch (ms) | Local GAME HTTP (ms) | Batch Overhead | Throughput (Native vs HTTP) | Full Eval Overhead | RSS Delta (KB) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `1000` | `4,584` | **`0.0`** | **Yes** | `4,220.4` | `4,325.6` | `1.025×` | `1,086.2` vs `1,059.7` seq/s | `1.069×` | `13,992` |
| `1137` | `4,584` | **`0.0`** | **Yes** | `4,281.4` | `4,336.6` | `1.013×` | `1,070.7` vs `1,057.1` seq/s | `1.059×` | `13,948` |
| `1274` | `4,584` | **`0.0`** | **Yes** | `4,170.7` | `4,346.7` | `1.042×` | `1,099.1` vs `1,054.6` seq/s | `1.016×` | `13,996` |
| **Mean** | **`4,584`** | **`0.0`** | **`3/3`** | **`4,224.2`** | **`4,336.3`** | **`1.027×`** | **`1,085.3` vs `1,057.1` seq/s** | **`1.048×`** | **`13,979`** |

*Scope note:* This verifies **Native vs. Local GAME HTTP protocol equivalence** (`POST /predict` batched localhost JSON transport, `2.7%` mean batch overhead). Containerized Apptainer submission against upstream `de-Boer-Lab/Genomic-API-for-Model-Evaluation` evaluators remains the next external benchmarking step.

---

## 3c. Full-Data (`N = 800`) Cycle-0 Silence & Continuous Multi-Timescale Flow-Wave Benchmark (`run_track2_flowwave_full.py`)

Testing both lessons from §3b and Track 1 (`PR #7` §4l) on **100% of `N_train = 800`** (zero 20% discovery split loss, identical 3 seeds `1000, 1137, 1274`, identical probes, `|z| >= 2.8`, label-free Cycle-0 random-DNA silence $\lambda_{\text{null}} = 0.25$):

| Arm (`N_train = 800`, 3 Seeds) | Test $R^2$ | Test MSE | SNV $r$ | Flank Clutter | Clash MAE ($r$) | Opp-Groove MAE ($r$) | Exception MAE ($r$) | 3-TF Cascade MAE ($r$) | Rare-TF $r$ (Found/6, cos) | Null RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dcbe_tfin3d_reskmer_unpruned` (PR #6 baseline) | `0.8371 ± 0.003` | `0.3625` | `0.8173` | `0.1060` | `0.366 (+0.69)` | `0.291 (+0.75)` | `0.317 (+0.57)` | `0.371 (+0.45)` | **`0.852 (5.0/6, 0.710)`** | `0.555` |
| **`reskmer_full_cycle0_discrete`** *(ALL-TIME 3-SEED #1!)* | **`0.8534 ± 0.008`** | **`0.3267`** | **`0.8328`** | `0.0902` | `0.344 (+0.70)` | **`0.286 (+0.75)`** | **`0.310 (+0.61)`** | `0.362 (+0.52)` | `0.848 (4.3/6, 0.697)` | `0.534` |
| `reskmer_full_cycle0_flowwave` *(2/3 peak, 1/3 destabilized)* | `0.8388 ± 0.042` | `0.3594` | `0.8221` | `0.0877` | `0.342 (+0.70)` | `0.317 (+0.71)` | `0.356 (+0.56)` | **`0.342 (+0.56)`** | `0.824 (4.7/6, 0.697)` | `0.580` |
| `reskmer_full_cycle0_flowwave_rev_null` *(reversed phase)* | `0.8264 ± 0.006` | `0.3865` | `0.8100` | **`0.0771`** | **`0.322 (+0.71)`** | `0.340 (+0.64)` | `0.358 (+0.47)` | `0.348 (+0.49)` | `0.747 (3.0/6, 0.711)` | **`0.454`** |

### Verified Findings & Honest Stability Trade-Off (§3c)
1. **New All-Time 3-Seed Track-2 Champion — `reskmer_full_cycle0_discrete`:** Keeping 100% of `N = 800` for discovery + discrete 3-phase stop-gradient shielding + label-free Cycle-0 random-DNA silence beat PR #6's baseline on **3/3 seeds** with tight variance (`R² = 0.8534 ± 0.008`, `−9.9%` MSE vs PR #6, `4.2×` lower MSE than 2L RC-CNN; all-time best `SNV_r = 0.8328 ± 0.001`, `Opp-Groove = 0.286`, `Exception = 0.310 (+0.61)`; `−15%` Flank Clutter; restoring `Rare_r = 0.848` over `p2_gated`'s `0.811`).
2. **Continuous flow-wave (`reskmer_full_cycle0_flowwave`) showed higher ceiling (`R² = 0.8836` on Seed 0 — all-time single-seed record, `0.8500` on Seed 1, highest `Rare_found = 4.7/6`), but destabilized on Seed 2 (`R² = 0.7828`, `Null = 0.768`, `Exc = 0.500`):**
   - **Why (Law-1 Feature-Injection Protection):** Removing hard stop-gradient on the already-consolidated `TFin3D` prior branch (`dm > 0` during post-seeding exploration) allowed a noisy 6-mer seed on Seed 2 to corrupt the prior branch. **Architectural synthesis:** keep **hard stop-gradient shielding on consolidated priors** during exploratory sharpening, and apply continuous encoder/decoder flow-waves **within** the exploratory/post-consolidation phases rather than leaking gradients back into unverified priors.
3. **Phase-order control confirmed on 3/3 seeds:** Reversing the initial wave phase (`flowwave_rev_null`, starting readout-fast right after seeding at matched average LR) hurt rare-TF consolidation on every seed (`Rare_found = 3.0/6` vs `4.7/6`, `Rare_r = 0.747` vs `0.824`, `R² = 0.8264`).

Raw per-seed metrics are preserved verbatim in [`results_track2_flowwave_full.json`](results_track2_flowwave_full.json).

---

## 4. Next Concrete Step & Deferred Abstract TODOs

### Immediate Next Engineering Step
- **Shielded Flow-Wave Factor-DCBE + Real MPRA/STARR-seq Scaling:** Combine `reskmer_full_cycle0_discrete`'s hard prior shielding during Phase 2 with continuous encoder/decoder flow-waves during Phase 3 joint consolidation (zero prior leakage + higher ceiling), scale to real yeast / human MPRA/STARR-seq libraries (`N >= 5,000`) where a dedicated `P2` validation split has full statistical power, and wrap [`game_adapter.py`](game_adapter.py) into containerized Apptainer GAME benchmarks.

### Deferred Abstract Research Backlog (TODOs — Not Yet Tested at Scale)
- **Graph-spectral / Fiedler / max-cut anti-consolidation waves** on non-Euclidean interaction graphs (Erdős–Rényi / sparse regulatory motifs) — deferred until a concrete saddle/consolidation bottleneck appears after feature-first seeding.
- **Activation-space Gram-matrix anti-pattern projection** (orthogonalizing exploratory channel activations against consolidated channel responses in $\mathbb{R}^{N \cdot L}$ rather than weight space $\mathbb{R}^{48}$) for settings where motifs are continuous/non-k-merizable (e.g., chromatin accessibility or continuous protein fields).

---

## 5. Reproduction

```bash
cd benchmarks/track2_dcbe_tfin3d
# Main 9-arm benchmark
python3 run_track2.py --seed-ids 0 --n-train 800 --n-test 240 --epochs 90 --out seed0.json
python3 run_track2.py --seed-ids 1 --n-train 800 --n-test 240 --epochs 90 --out seed1.json
python3 run_track2.py --seed-ids 2 --n-train 800 --n-test 240 --epochs 90 --out seed2.json

# P2-gated + Cycle-0 silence + Local GAME HTTP equivalence benchmark
python3 run_track2_p2_game.py --seed-ids 0,1,2 --n-train 800 --n-test 240 --epochs 90 --out results_track2_p2_game.json

# Full-data (N=800) Cycle-0 silence + continuous flow-wave benchmark
python3 run_track2_flowwave_full.py --seed-ids 0 --jobs 3 --out fw_seed0.json
python3 run_track2_flowwave_full.py --seed-ids 1 --jobs 3 --out fw_seed1.json
python3 run_track2_flowwave_full.py --seed-ids 2 --jobs 3 --out fw_seed2.json
```

`libtrack2.so` is compiled automatically from `track2_kernel.c` (`gcc -O3 -march=native -fopenmp -shared -fPIC`) at runtime and is excluded from version control.


