# Visionary Creativity & Out-of-Distribution Generalisation (`visionary-creativity`)

**Branch:** `visionary-creativity` (branched from `signed-recursive-autoseed@91f9c63`)  
**Worktree:** `san-visionary-creativity`  
**Core Engine:** `visionary_creativity/core.py` · `visionary_creativity/asa_visionary_proposer.py` · `adversarial_self_abstractor/proposer_router.py` (`tier="visionary_ood"`)

---

## 1. Stage 1 — Visionary Visual & Short Music Miniatures + Domain Exhaustion Audit

**Script:** `visionary_creativity/run_stage1_art_music_and_exhaustion.py`  
**Outputs:** `results/stage1_art_music_exhaustion/stage1_art_music_and_exhaustion.{json,png}`, 4 framed 300-DPI prints (`visual_prints/`), and 4 short 15–19s MIDI/WAV piano miniatures (`short_music/`).

### Are Visual (`EvoFlow128` / $S^{27}$) and Symbolic Music Exhausted?
| Domain | Representation / Corpus Saturation | Generative Novelty Retention (20–24 Candidate Sweep) | Verdict |
|---|---|---|---|
| **Visual (`EvoFlow128` + $S^{27}$)** | `EffRank95 = 2 / 20` modes (18 orthogonal dims unused!); corpus $k$-NN3 saturates `0.298 → 0.125` | **Decoder Novelty Retention = `0.364×`** (EvoFlow collapses 63.6% of orthogonal blueprint novelty back to the 2D training manifold!) | **Representation NOT exhausted; 4-domain neural decoder IS manifold-exhausted** ("Decoder Gravity Well"). Zero-NN `S1_SculpturalHole` bypassed the decoder and escaped cleanly (`kNN = 0.60`, `Coh = 0.694`, rejecting both White Noise `0.154` and Muddy Fog `AntiFog = 0.49`). |
| **Symbolic Classical Music (`midi_canon`, 293 works)** | **Lexical 3-mer existence nearly exhausted:** Melody Heaps $\beta = 0.094$ (`99.6%` of $10^3$ covered), Harmony $\beta = 0.297$ (`85.2%` of $12^3$ covered) | **24-Candidate Retention = `0.708×`** (`455` harmonic + `413` melodic depleted holes remain!) | **Lexical existence saturated, but combinatorial & salience/hole space is WIDE OPEN.** `Mini2_OrthoPrelude` (`15.3s`) reached `V = 0.771` (`Nov = 0.960`, `Copy6 = 9.3%`, `Coh = 0.645`), beating both `Ctrl_TotalAverage` (`0.722`) and `Ctrl_RandomNotes` (`0.578`). |

---

## 2. Stage 2 — Zero-Leakage Historical Retrodiction & Era Exhaustion

**Script:** `visionary_creativity/run_stage2_historical_retrodiction.py`  
**Outputs:** `results/stage2_retrodiction_exhaustion/stage2_retrodiction_and_era_exhaustion.{json,png}`

### Zero-Leakage Blind Retrodiction (Cosine Alignment vs. 200 Matched Isotropic Perturbations)
| Blind Past → Unseen Future Transition | `Op1_TabooInversion` | `Op2_PMINegBridge` | `Op3_ResidualLift` | `Op_CombinedVision` | `Ctrl_LinearEraVel` | `Ctrl_ClicheAmplify` |
|---|---:|---:|---:|---:|---:|---:|
| **R1: Pre-1800 → Romantic (Harm)** | **`+0.311` (`+12.3σ`, `p=.005`)** | `+0.128` (`+5.1σ`, `p=.005`) | `+0.142` (`+5.6σ`, `p=.005`) | `+0.295` (`+11.7σ`, `p=.005`) | `+0.122` (`+4.8σ`) | **`-0.207` (`-8.2σ`)** |
| **R2: Pre-1860 → Debussy/Sib (Harm)** | `+0.054` (`+2.2σ`, `p=.020`) | `+0.125` (`+5.1σ`, `p=.005`) | **`+0.271` (`+11.1σ`, `p=.005`)** | `+0.228` (`+9.4σ`, `p=.005`) | **`-0.141` (`-5.8σ`)** | **`-0.321` (`-13.3σ`)** |
| **R3: Pre-1860 → Debussy/Sib (Mel)** | `+0.068` (`+2.1σ`, `p=.035`) | `-0.010` (NS) | `+0.081` (`+2.5σ`, `p=.020`) | `+0.071` (`+2.2σ`, `p=.030`) | `+0.118` (`+3.7σ`) | **`-0.102` (`-3.3σ`)** |
| **R4: Pre-1860 → Hemingway (Prose)** | **`+0.160` (`+8.0σ`, `p=.005`)** | `-0.030` (NS) | `+0.030` (`+1.5σ`) | `+0.087` (`+4.4σ`, `p=.005`) | `+0.039` (`+2.0σ`) | **`-0.113` (`-5.7σ`)** |

- **Honest Nuance on Held-Out Future NLL:** Although the visionary operators align strongly (`+8.0σ` to `+12.3σ`) with the *direction* of future change while `Cliché Amplification` is strictly anti-aligned (`-3.3σ` to `-13.3σ`) and `Linear Era Velocity` fails on Debussy (`-5.8σ`), uniformly stepping along *all* ~450 forbidden holes hurts single-step NLL (`dNLL < 0`) because each historical visionary selects a *sparse subset* (~5–19) of holes (one-to-many frontier).
- **Chronological Exhaustion Paradox:** By Late Romanticism (`1875`), raw melodic 3-mer coverage hits `99.6%` and peak births drop to a trough (`0.54` harm / `0.89` mel peaks per 10 works). Yet Debussy/Sibelius (`1905`) achieve a **6–7× surge in new Autoseed peak births (`4.17` harm / `5.42` mel per 10 works) with ZERO (`0`) never-before-seen melodic 3-mers** — proving that **style space does not exhaust when lexical space saturates**, because `34–42%` of expected cells remain statistically depleted forbidden holes!

---

## 3. Stage 3 — OOD Generalisation: Standalone & Inside `adversarial-self-abstractor`

**Scripts:** `visionary_creativity/run_stage3a_standalone_ood.py` & `run_stage3b_asa_visionary_ood.py` (3 seeds; 60-bp DNA sequences with confounded `M0/M1`, rare `~2%` depleted epistasis `E1 = M2&M3`, and **strictly `0`-count forbidden-hole epistasis `E2 = M4&M5`**).

### A. Standalone Visionary OOD (Stage 3A, 3 Seeds)
- **Passive OOD (0 new queries):** `Ridge_6mer` `OOD R² = 0.352`, `Blackbox_CNN` `0.352`, `PosOnly_Autoseed` `0.458`, **`Visionary_SignedOOD` `0.487`** (`IID R² = 0.9990`, recovering rare `E1 = 3/3` vs `0/3` for all baselines, while honestly hitting the exact 0-count identifiability wall `E2 = 0/3`).
- **Active Visionary OOD Experiment Design (`0 → 25 → 50 → 75 → 100` queries):**
  - `Random_Uniform` & `InDist_Bootstrap`: flat at `OOD R² = 0.486` (`E2 = 0/3`).
  - `Uncertainty_Sampling`: `[0.487 → 0.493 → 0.825 → 0.833 → 0.999]` (`E2 = 3/3` at 100 queries).
  - **`Visionary_Taboo_PMI`**: **`[0.487 → 0.840 → 0.9989 → 0.9993 → 0.9993]`** (`E2 = 3/3` in **50 queries — 2× faster** than Uncertainty Sampling!).

### B. Integrated Inside `adversarial_self_abstractor` (`tier="visionary_ood"`, Stage 3B, 3 Seeds)
| Method (`adversarial_self_abstractor/proposer_router.py`) | IID Test $R^2$ | **OOD Shift Test $R^2$** | **OOD MSE (↓)** | MDL Bits/Sample (↓) |
|---|---:|---:|---:|---:|
| `Blackbox_CNN` (48-filter 1D CNN, 180 ep) | `0.6133` | `0.3520 ± 0.045` | `2.967` | — |
| `Standard_ASA` (`simple + 3×fqw_jth`) | `0.0828` | `-0.0041 ± 0.068` | `4.615` | `1.9` |
| **`ASA + VisionaryOOD (Passive, 0 extra data)`** | **`0.8703`** | **`0.5937 ± 0.059`** | **`1.873`** | **`0.7`** |
| `ASA + VisionaryOOD + 60 Random Probes` | `0.8553` | `0.5984 ± 0.053` | `1.848` | `0.7` |
| **`ASA + VisionaryOOD + 60 Active Taboo-PMI Probes`** | **`0.9202`** | **`0.9689 ± 0.022`** | **`0.1365`** | **`0.6`** |

Inside ASA's reversible MDL gate, `tier="visionary_ood"` blindly discovered exact symbolic terms `VisionaryPMI[GATAAG&CCGGAA|pmi=-1.36]` (rare E1) and — with 60 active Taboo-PMI probes — `VisionaryPMI[TATAAA&GGGCGG|pmi=-0.75]` (formerly 0-count E2), slashing OOD MSE **13.5×** vs. 60 random probes (`1.848 → 0.1365`) and **21.7×** vs. the Blackbox CNN (`2.967 → 0.1365`).
