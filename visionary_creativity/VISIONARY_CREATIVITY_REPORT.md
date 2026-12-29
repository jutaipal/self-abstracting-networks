# Visionary Creativity & Out-of-Distribution Generalisation (`visionary-creativity`)

**Branch:** `visionary-creativity` (branched from `signed-recursive-autoseed@91f9c63`)  
**Worktree:** `san-visionary-creativity`  
**Core Engine:** `visionary_creativity/core.py` · `visionary_creativity/asa_visionary_proposer.py` · `adversarial_self_abstractor/proposer_router.py` (`tier="visionary_ood"` & `tier="visionary_ood_bio"`)

---

## 0. Stage 0 — Empirical 4-Axis Autoseed Decomposition of Historical Style Shifts

**Script:** `visionary_creativity/run_stage0_style_shift_audit.py`  
**Outputs:** `results/stage0_style_shift_audit/style_evolution_autoseed_audit.{json,png}`

Across 250 years of Classical Music (`midi_canon`, 299 works), 115 years of English Prose (`Austen → Brontës → Hemingway`, zero character names), and the $S^{27}$ RI-MWS visual manifold (exact Anti-Cat Print 23 space), decomposing **Old Style → New Style** into *(1) Feature Birth & Taboo Inversion (`Hole→Peak`), (2) Old-Peak Re-weighting, (3) PMI-Negative Combinatorial Rewiring, and (4) Peak-vs-"What Remains" Rebalancing* revealed:
- **Evolutionary shifts** (`Classical → Romantic` harmony $\rho = +0.96$, `Austen → Brontës` `0` taboo flips) live mainly in **re-weighting existing features + shifting "what remains"** (`Anti-Style Residual AUC = 0.674` and `0.975`).
- **Visionary ruptures** (`Canon → Debussy/Sibelius`, `19th-C → Hemingway`) fire all four axes together, led by **Selective Taboo Inversion** (Debussy/Sibelius flip `AUG_SUS_THK→AUG_SUS_THK→OCT` from **$z = -9.2 \to +2.1$** and flip **19 melodic taboos** while executing the classical melodic turn `STEP+→STEP-→STEP+` from **$z = +16.7 \to -4.9$**), **heavy combinatorial rewiring** (`43.1%` of harmonic pairs), and **cross-layer Peak/Residual splitting** (sharpening harmonic peaks `18.4% → 30.2%` while dissolving melodic peaks `10.0% → 3.1%` into diffuse residual atmosphere).
- **Visual $S^{27}$ Goldilocks Band:** Every natural visual style (`Cats`, `Humans`, `Flowers`, `Mona Lisa`, `Pearl Earring`) preserves `78–87%` of shared low-level $S^{27}$ peaks (`Mona Lisa` Sfumato shifts toward residual `12.5%`, ratio `6.53`; Vermeer Chiaroscuro sharpens peaks `87.1%`, ratio `8.58`), whereas pure `Zero-NN Anti-Cat Print 23` puts `97.3%` mass into forbidden holes, exiting natural physics into op-art interference.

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

- **Honest Nuance on Held-Out Future NLL:** Uniformly boosting *all* ~450 forbidden holes hurts single-step future NLL (`dNLL < 0`), because visionary creativity is **one-to-many** — each real visionary selects a sparse subset (~5–19) of holes rather than all holes at once.
- **Chronological Exhaustion Paradox:** By Late Romanticism (`1875`), raw melodic 3-mer coverage hits `99.6%` and peak births drop to a trough (`0.54` harm / `0.89` mel peaks per 10 works). Yet Debussy/Sibelius (`1905`) achieve a **6–7× surge in new Autoseed peak births (`4.17` harm / `5.42` mel per 10 works) with ZERO (`0`) never-before-seen melodic 3-mers** — proving style space stays wide open (`34–42%` depleted holes left) even after lexical saturation!

---

## 3. Stage 3 — Controlled OOD Generalisation: Standalone & Inside `adversarial-self-abstractor`

**Scripts:** `visionary_creativity/run_stage3a_standalone_ood.py` & `run_stage3b_asa_visionary_ood.py` (3 seeds; 60-bp DNA sequences with confounded `M0/M1`, rare `~2%` depleted epistasis `E1 = M2&M3`, and **strictly `0`-count forbidden-hole epistasis `E2 = M4&M5`**).

### A. Standalone Visionary OOD (Stage 3A, 3 Seeds)
- **Passive OOD (0 new queries):** `Ridge_6mer` `OOD R² = 0.352`, `Blackbox_CNN` `0.352`, `PosOnly_Autoseed` `0.458`, **`Visionary_SignedOOD` `0.487`** (`IID R² = 0.9990`, recovering rare `E1 = 3/3` vs `0/3` for all baselines, while honestly hitting the exact 0-count identifiability wall `E2 = 0/3`).
- **Active Visionary OOD Experiment Design (`0 → 25 → 50 → 75 → 100` queries):** `Visionary_Taboo_PMI` jumped **`OOD R² = 0.487 → 0.840 → 0.9989 → 0.9993`** (`E2 = 3/3` in **50 queries — 2× faster** than Uncertainty Sampling, while Random & Bootstrap stayed flat at `0.486`).

### B. Integrated Inside `adversarial_self_abstractor` (`tier="visionary_ood"`, Stage 3B, 3 Seeds)
| Method (`adversarial_self_abstractor/proposer_router.py`) | IID Test $R^2$ | **OOD Shift Test $R^2$** | **OOD MSE (↓)** | MDL Bits/Sample (↓) |
|---|---:|---:|---:|---:|
| `Blackbox_CNN` (48-filter 1D CNN, 180 ep) | `0.6133` | `0.3520 ± 0.045` | `2.967` | — |
| `Standard_ASA` (`simple + 3×fqw_jth`) | `0.0828` | `-0.0041 ± 0.068` | `4.615` | `1.9` |
| **`ASA + VisionaryOOD (Passive, 0 extra data)`** | **`0.8703`** | **`0.5937 ± 0.059`** | **`1.873`** | **`0.7`** |
| `ASA + VisionaryOOD + 60 Random Probes` | `0.8553` | `0.5984 ± 0.053` | `1.848` | `0.7` |
| **`ASA + VisionaryOOD + 60 Active Taboo-PMI Probes`** | **`0.9202`** | **`0.9689 ± 0.022`** | **`0.1365`** | **`0.6`** |

---

## 4. Stage 4 — Real Biological Stress Tests & Honest Open Walls (`tier="visionary_ood_bio"`)

**Scripts:** `run_stage4_real_biology_sahu_and_tfin3d_ood.py` & `run_stage4a_sahu_real_ood.py`  
**Outputs:** `results/stage4_real_biology_ood/stage4_real_biology_ood.{json,png}`

### A. Track 4B — Real Degenerate Human `TFin3D` Crystal PWMs (Continuous Boltzmann OOD, 3 Seeds)
Using 6 real Tier-1 human crystal PFMs (`FOXG1`, `ESR1`, `E2F8`, `SOX18`, `TBX3`, `BARHL2`) with continuous double-stranded Boltzmann occupancy (NOT exact strings!):
- **Positive Result (Passive OOD):** `ASA_VisBio_Passive` reached **`IID R² = 0.6447`** (vs `Blackbox_CNN = 0.1967`, `Standard_ASA = 0.0357`) and **`OOD R² = 0.3481 ± 0.255`** (vs `CNN = 0.1881`, `StdASA = 0.0017`, cutting OOD MSE from `1.845 / 1.497 → 1.203`), blindly recovering real crystal TF cores (`CGCTTA` = RC of `TBX3`, `GTTTTC` = RC of `FOXG1`).
- **Honest Open Wall 1 (Degenerate-PWM Active Probing):** Exact 6-mer probing (`ASA_VisBio_ActiveProbes60` `OOD R² = 0.336`) did **not** beat random probing (`0.391`) when binding sites carry 1–2 bp degeneracy; upgrading `propose_visionary_ood_probes` from exact 6-mers to **fuzzy PWM/Graph-PWM scanning** is the concrete next unlock.

### B. Track 4A — 100% Real Measured Human GP5d Enhancers (Sahu et al. 2022 STARR-seq, Official Splits)
- **Signed Autoseed Discovery:** Blindly recovered canonical human enhancer activators (`CATGCC / GGCATG` p53 `z = +9.19`, `ACATGT` `+8.62`, `GCCCGG` SP/KLF `+6.79`) and depleted forbidden holes (`AGATAT` `-4.02`, `TTTTTT / AAAAAA` poly-A/T `-3.74`).
- **Real High-GC OOD Collapse of Black-Box CNN:** Training on `GC ≤ 0.47` (`N=4,509`) and testing on official-test `GC > 0.47` (`N=564`) caused `BioDilatedCNN` to **invert below chance (`IID AUC = 0.541 → OOD High-GC AUC = 0.401`)**, confirming severe GC-shortcut overfitting.
- **Honest Open Wall 2 (Polygenic Low-SNR Single-Term MDL Wall):** On 170-bp binary `{0, 1}` STARR-seq at `N = 6,000`, individual 6-bp motifs contribute `< 0.5%` single-term MSE reduction, so both `StdASA` and `ASA+VisBio` cleanly respected zero-discovery (`Terms = []`, `AUC = 0.500`, refusing to overfit) rather than hallucinating shortcuts. Overcoming this polygenic low-SNR wall requires **batch-joint multi-motif BCE-MDL proposals** (evaluating a bank of top-10 signed peaks + holes jointly under Bernoulli log-likelihood rather than one-at-a-time Gaussian MSE).
