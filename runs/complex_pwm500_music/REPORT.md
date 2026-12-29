# Non-Additive Complex Benchmarks: Real-JASPAR2024 Epistatic `PWM500` & `autoseed_graph` Mozart/Haydn Quartets

This benchmark evaluates the Problem 1 (Anytime Telescoping Kraft Guard) + Problem 2 (Fluid-vs-Crystal MDL Switch) + Deployment ITSA upgrades on **two genuinely non-additive, complex domains** beyond largely additive MPRA/Sahu assays:
1. **Track A — Real-JASPAR2024 Epistatic `PWM500`** (`628` distinct real JASPAR 2024 CORE vertebrate PWMs in `128`-bp DNA; `71.6%` epistatic variance across spacing-gated AND-dimers, proximal steric repression, a `3.67%` rare catastrophic 2-TF switch, `486` weak polygenic tail PWMs + `96` weak pairs, and `128` inactive decoys), run in both **Track A1 (Raw 128-bp DNA, zero motif priors)** and **Track A2 (Exact 628-PWM Scan Arm)**.
2. **Track B — `autoseed_graph` Music (`Mozart` & `Haydn` Public-Domain String Quartets)** (verified $\ge 95$-year-old editions, strict quartet-level 60/20/20 splits with zero movement leakage, compiled C-core `autoseed_graph.fastmotifs` multi-scale graph-triad mining + Level-2 `motif_copy` returns + signed 3-grams, evaluated against an explicit **Order-1 Bigram Markov ceiling** and a 43.7k-param GPU **Causal GRU LM**).

![Complex PWM500 & Music Benchmark](complex_pwm500_music_kraft_fluid.png)

---

## 1. Track A1 — Raw 128-bp DNA Epistatic `PWM500` (Zero Motif Priors)
- **Data:** `N_train = 10,000`, `N_val = 2,500`, `N_test = 3,000`, `N_ood = 400`, exact duplicate & reverse-complement-free splits; standardized target units (exact `benchmarks/pwm500` protocol).
- **Explicit Additive Ceiling (`Additive_Oracle_Ceiling`, cheating with true latent 628 motif counts):** caps at **$R^2 = 0.5207$**, `epi_RMSE = 0.973`, `rare_RMSE = 1.117`, `cat_err (|e|>0.65) = 34.1%` — proving ~48–72% of variance is strictly non-additive.

| Model | Test $R^2$ | Epistatic RMSE | Rare E3 RMSE | Cat Err % | $q_{99}$ | Epistatic VEP $r$ | Decoy RMSE | $k_{\text{eff}}$ | Fluid? | Null FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Additive_Oracle_Ceiling` (true counts) | 0.5207 | 0.973 | 1.117 | 34.1% | 1.725 | — | — | 628 | — | — |
| `Blackbox_CNN` (Conv+Attn, GPU) | 0.3168 | 1.106 | 1.499 | 41.7% | 2.080 | 0.584 | 0.135 | 40,930 | — | — |
| `Legacy_Router` (`0.02 b/s` gate) | 0.2075 | 1.161 | 1.340 | 43.8% | 2.163 | 0.317 | 0.209 | 488 | False | 0 |
| `Kraft_CrystalOnly` (`proposer_router.py`) | **0.2751** | 1.145 | 1.430 | 42.7% | **2.028** | **0.568** | **0.154** | **335** | False | **0** |
| `Kraft_FluidConv` (**zero BB copy**) | **0.2958** | **1.111** | 1.428 | 42.7% | 2.077 | 0.557 | 0.163 | **351** | **True** | **0** |
| `Kraft_FluidAuto` (`HierL2` + `FluidConv`) | **0.2959** | 1.113 | 1.430 | 42.8% | 2.050 | 0.554 | 0.161 | 355 | **True** | **0** |

### Deployment Online ITSA on Raw DNA (OOD Epistatic Shift vs. Stationary IID Control)
- `Kraft_CrystalOnly`: OOD $R^2$ **`0.1357 -> 0.2844`** (`+0.1487`, 1 promotion); Stationary IID **`0.2941 -> 0.2941`** (`0` false promotions).
- `Kraft_FluidConv`: OOD $R^2$ **`0.1662 -> 0.3176`** (`+0.1514`, 1 promotion); Stationary IID **`0.3146 -> 0.3146`** (`0` false promotions).
- `Kraft_FluidAuto`: OOD $R^2$ **`0.1651 -> 0.3187`** (`+0.1536`, 1 promotion); Stationary IID **`0.3143 -> 0.3145`** (`0` false promotions).

---

## 2. Track A2 — Exact 628-PWM Scanned Epistatic `PWM500` (Same 128-bp Sequences)
| Model | Test $R^2$ | Epistatic RMSE | Rare E3 RMSE | Cat Err % | $q_{99}$ | Terms (Epi) | $k_{\text{eff}}$ | Fluid? | Perm Null FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Additive_628Scan_Ridge` (Ceiling) | 0.3361 | 1.109 | 1.448 | 41.0% | 2.046 | 628 (0) | 628 | — | — |
| `Kraft_Crystal_Epistatic` | 0.4436 | 1.020 | 1.488 | 34.9% | 2.089 | 9 (3) | **10** | False | **0** |
| `Legacy_Fixed_Epistatic` | 0.4600 | 0.992 | 1.341 | 34.1% | 2.004 | 12 (5) | 13 | False | 0 |
| **`Kraft_Crystal_Plus_FluidRidge`** | **0.4667** | **0.987** | **1.331** | **34.1%** | **2.003** | 9 (3) | 248 | **True** | **0** |

- **Key mechanistic finding:** `Kraft_Crystal_Plus_FluidRidge` recovers the exact rare `3.67%` catastrophic 2-TF switch `('gpair', 12, 13)` (`+122.5` val bits) and spacing-gated dimer (`+392.7` val bits), then unlocks the Problem-2 Fluid Ridge adapter for the 486-PWM weak polygenic tail — beating `Additive_628Scan_Ridge` by **`+0.1306 R²`** (`0.4667` vs `0.3361`) and beating `Blackbox_CNN` (`0.3168`) by **`+0.1499 R²`**.
- **Honest JASPAR paralog note (F45):** On real JASPAR 2024 vertebrate PWMs, 2 nominal decoy accessions (`563`, `586`) shared strong sequence homology with active core TFs and entered via high validation gain (`+57` to `+201` bits) — the exact affinity-arm paralog cross-firing noted in `benchmarks/pwm500/README.md`. On the label-permuted pure null, decoy FP is strictly **0**.

---

## 3. Track B — `autoseed_graph` Mozart & Haydn Public-Domain String Quartets
- **Corpus:** Verified $\ge 95$-year-old editions (`Breitkopf` 1881–1882; `Bremner`/`Pleyel`/`Offenbach`/`Richault`/`Trautwein` 1772–1843); strict quartet-level 60/20/20 splits (Mozart 16/5/6 quartets; Haydn 30/10/10 quartets).
- **Graph engine:** Compiled C-core `autoseed_graph.fastmotifs` (`count_fragments` + Huddinge-1 `local_maxima` + shoulders) over 4-edge-type multi-scale music graphs (`step+1`, `beat+2`, `bar+4`, `phrase+8`) + Level-2 `motif_copy` / `period_copy` returns.

| Composer | Model | Test NLL (bpe) | Gain vs Bigram | Rare-Stratum bpe | Cat >5b % | $q_{99}$ | Rules (Neg) | $k_{\text{eff}}$ | Fluid? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Haydn** | `Bigram_Order1_Ceiling` | 3.5090 | +0.0000 | 4.872 | 10.82% | 6.459 | 0 | 240 | — |
| **Haydn** | `Autoseed_OneShot_Graph` | 3.4316 | +0.0774 | 4.846 | 11.66% | 6.794 | 4 (0) | 244 | — |
| **Haydn** | `Legacy_FixedGate_ASE` | 3.3969 | +0.1121 | 4.849 | 12.29% | 6.854 | 20 (1) | 260 | — |
| **Haydn** | `Kraft_Autoseed_Crystal` | **3.3901** | **+0.1189** | 4.857 | 12.29% | 6.903 | **15 (1)** | 255 | False |
| **Haydn** | `Causal_Neural_GRU_LM` | 3.3450 | +0.1639 | 4.672 | 12.94% | 7.215 | 0 | 43,688 | — |
| **Haydn** | **`Kraft_Crystal_Plus_FluidLM`** | **3.3134** | **+0.1956** | **4.659** | **11.94%** | 7.179 | 15 (1) | **4,676** | **True** |
| **Mozart** | `Bigram_Order1_Ceiling` | 3.4014 | +0.0000 | 4.784 | 6.82% | 6.630 | 0 | 240 | — |
| **Mozart** | `Autoseed_OneShot_Graph` | 3.3328 | +0.0686 | 4.825 | 10.16% | 6.812 | 4 (0) | 244 | — |
| **Mozart** | `Legacy_FixedGate_ASE` | 3.3067 | +0.0947 | 4.791 | 10.63% | 7.040 | 18 (2) | 258 | — |
| **Mozart** | `Kraft_Autoseed_Crystal` | 3.3261 | +0.0753 | 4.810 | **9.28%** | 6.881 | **5 (0)** | **245** | False |
| **Mozart** | `Kraft_Crystal_Plus_FluidLM` | 3.3261 | +0.0753 | 4.810 | 9.28% | 6.881 | 5 (0) | 245 | False (`210b < 350b`) |
| **Mozart** | `Causal_Neural_GRU_LM` | 3.2791 | +0.1222 | 4.705 | 12.76% | 6.955 | 0 | 43,688 | — |

### Online Causal Movement ITSA, Composer Identity & Strict Null Controls
- **Online ITSA on unseen held-out movements (Problem-2 Fluid-vs-Crystal Switch):**
  - **Mozart (16 movements, 7,232 tokens):** `3.2724 -> 3.1688 bpe` (**`-0.1036 bpe`**; modes: `11 fluid_shift, 1 crystal_recal, 4 frozen`), beating even the 43.7k-param GRU LM (`3.2791`).
  - **Haydn (33 movements, 18,912 tokens):** `3.3027 -> 3.2188 bpe` (**`-0.0839 bpe`**; modes: `29 fluid_shift, 1 crystal_recal, 3 frozen`), beating even the 43.7k-param GRU LM (`3.3450`).
  - **Honest F45 tail trade-off:** Online movement-local `fluid_shift` substantially reduces mean NLL (`-0.084` to `-0.104 bpe`) but increases coda/modulation `q99` tail surprise (`6.93 -> 8.06` Mozart; `7.22 -> 8.34` Haydn) when a movement enters an abrupt new section.
- **Composer Attribution (Mozart vs Haydn untouched test quartets):** `Bigram AUROC = 0.6100` -> `Kraft_Autoseed_Crystal AUROC = 0.6215`.
- **Null Control 1 (Training Stationary-Markov Null, 10 independent corpora):** `Legacy_FixedGate_ASE` hallucinated **35 phantom rules in 8/10 runs (`80%` FWER)** vs **`Kraft_Autoseed_Crystal` `0/10` (`0%` FWER, 0 phantom rules)**!
- **Null Control 2 (Deployment Stationary-Movement Null, 100 movements / 25,600 tokens):** **`0 / 100 = 0.0%` false adaptation rate, `+0.0000 bpe` null NLL penalty**.

---

## Reproducibility
- Track A script & JSON: `benchmarks/benchmark_pwm500_epistatic_kraft_fluid.py`, `runs/complex_pwm500_music/pwm500_epistatic_kraft_fluid_results.json`
- Track B script & JSON: `benchmarks/benchmark_music_autoseed_kraft_fluid.py`, `runs/complex_pwm500_music/music_autoseed_kraft_fluid_results.json`
- Figure script: `benchmarks/plot_complex_pwm500_music.py`
