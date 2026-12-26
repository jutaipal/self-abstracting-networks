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

## 4. Next Concrete Step & Deferred Abstract TODOs

### Immediate Next Engineering Test (Falsifiable Prediction)
- **`P2`-Gated / Validation-Confirmed Residual Seeding in Factor-DCBE:** Gate residual 6-mer seeds by strict significance (`|z| >= 3.5`) + independent validation-split confirmation before allowing exploratory channels to enter Phase 3 readout/sterics (and add L1 pruning on exploratory `v_out`). **Prediction:** retains `5/6` rare recovery while dropping `Flank Clutter` from `0.106 → ~0.058` and pushing `Test R²` from `0.837 → >0.88` and `SNV_r` from `0.817 → >0.88`.
- **External Benchmark Scaling:** Integrate `Factor-DCBE` + `reskmer` into GAME-compatible evaluators (`pilot/rung3-full-hybrid` and real yeast / human MPRA/STARR-seq datasets).

### Deferred Abstract Research Backlog (TODOs — Not Yet Tested at Scale)
- **Graph-spectral / Fiedler / max-cut anti-consolidation waves** on non-Euclidean interaction graphs (Erdős–Rényi / sparse regulatory motifs) — deferred until a concrete saddle/consolidation bottleneck appears after feature-first seeding.
- **Activation-space Gram-matrix anti-pattern projection** (orthogonalizing exploratory channel activations against consolidated channel responses in $\mathbb{R}^{N \cdot L}$ rather than weight space $\mathbb{R}^{48}$) for settings where motifs are continuous/non-k-merizable (e.g., chromatin accessibility or continuous protein fields).

---

## 5. Reproduction

```bash
cd benchmarks/track2_dcbe_tfin3d
python3 run_track2.py --seed-ids 0 --n-train 800 --n-test 240 --epochs 90 --out seed0.json
python3 run_track2.py --seed-ids 1 --n-train 800 --n-test 240 --epochs 90 --out seed1.json
python3 run_track2.py --seed-ids 2 --n-train 800 --n-test 240 --epochs 90 --out seed2.json
```

`libtrack2.so` is compiled automatically from `track2_kernel.c` (`gcc -O3 -march=native -fopenmp -shared -fPIC`) at runtime and is excluded from version control.
