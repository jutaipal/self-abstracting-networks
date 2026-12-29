# Recursive Signed Autoseed — Report, Negative Findings & Open Walls

**Branch:** `signed-recursive-autoseed` (`jutaipal/self-abstracting-networks`)  
**Engine:** `signed_recursive_autoseed/engine.py` (100% domain-independent)  
**Validation:** `signed_recursive_autoseed/validate_synthetic.py` (`results/synthetic_validation.{json,png,pdf}`)  
**Music Application:** `signed_recursive_autoseed/music_adapter.py` (`results/music_signed_recursive_audit.{json,png,pdf}`)

---

## 1. Domain-Independent Synthetic Falsification & 4-Way Ablation

| Suite | Positive-Only | Negative-Only | Non-Recursive Signed | **Recursive Signed (Full)** |
|---|---:|---:|---:|---:|
| **1. Pure Noise (20 seeds)** | — | — | — | Disc L0/L1/L2 FP = `0% / 0% / 20%`; **Confirmed 0-Discovery = `100% (20/20)`** |
| **2. Signed Peaks / Absent / Enriched-Region Neg Shoulder** | `1/3` (Peak only) | `2/3` (misses Peak) | `3/3` | **`3/3` Confirmed** (`PosPeak`, `Absent c=0`, `NegShoulder inside enriched flank`) |
| **3. Zero-Marginal (L2 XOR + Exclusion + Lag-2 Swap)** | Excl=`False`, XOR=`4/8`, `1.030b`, Adv=`0.955` | Swap=`False`, XOR=`4/8`, `0.385b`, Adv=`1.000` | `0/3`, `0.013b`, Adv=`0.999` | **Excl=`True`, Swap=`True`, XOR=`8/8`**, `1.027b`, MDL=`2538.7b` *(Premature no-lower loses Exclusion: `0.961b`, Adv=`0.970`)* |
| **4. Planted 3-Level Signed Hierarchy (5 mechanisms)** | `2/5`, `0.397b`, MDL=`1023.7b`, Adv=`1.000` | `3/5`, `0.359b`, MDL=`900.3b`, Adv=`0.905` | `1/5`, `0.284b`, MDL=`752.0b`, Adv=`0.892` | **`5/5` Confirmed**, **`0.560b`**, **MDL=`1489.9b` (`9` rules)**, **Fresh Adv AUROC = `0.518`** |

### Key Negative Findings Caught During Falsification
1. **Post-Selection BH-FDR Bug (Round 0 → Fixed):** Screening candidates by `|z| >= 2.6` before passing them to `bh_fdr()` initially yielded `90%` L1 and `40%` L2 false positives on pure noise. Passing the true tested count `m_total` eliminated L1 FPs (`90% → 0%`) and achieved **`100% (20/20)` confirmed zero-discovery** on pure noise.
2. **Sequential Rule Starvation & Marginal Drift (Round 1 → Fixed in Round 2):** Sequential `[L0, L1, L2]` greedy ordering under a 24-rule cap caused `signed` (`0.479 b/bar`, `AdvAUC = 0.913`) to trail `positive_only` (`0.504 b/bar`, `AdvAUC = 0.870`) on real music while drifting on `marg_9/5/3`. Adding **best-first Discovery MDL ranking**, **exact convex Discovery-only L-BFGS-B joint weight refitting**, and universal Level-2 **`conditional_motif_return`** (`P ∈ {2, 4, 8}`) lifted `signed` above all ablations (`0.548 b/bar`, `MDL = 3959.1 b`, `AdvAUC = 0.834`, and `AdvAUC = 0.518` on Synthetic Suite 4).
3. **Unresolved Phase-Clock Residual in Suite 3 (`AdvAUC = 0.959`):** Even with `1.027 b/ev` saved and all 3 mechanisms recovered, `MDLResidualModel` is time-stationary and lacks an explicit phase clock (`t mod 4`), which the fresh adversary detects cleanly.

---

## 2. Music Application: Track AP Family Audit & Independent Real-Corpus Confirmation

### A. Track AP Audit (Strictly ONE Related Family, `n_independent = 1`)
All three Track AP WAVs (`01_g3_duet`, `02_g3_trio`, `03_ballad_duet`) reuse the exact same 6 phrase/chord templates (`PHRASE_MOORE_Q1`, `PHRASE_YNGWIE_A1`, `TRADE_MOORE_2B_A`, `TRADE_YNGWIE_2B_A`, `FINALE_LEAD_MAIN`, `BASE_8BAR_CHORDS`) with `0` harmonic modulations, `0.0%` varied-repeat rate, and `0.0%` quiet backing-band dropout bars (`bar_rms_cv = 0.14–0.20`).
- **Matched Exchanged-Answer Test on Track AP (Honest Negative Finding):** `genuine_head_contour_cos = 0.014` vs. `exchanged = 0.049` (`p = 0.518`); `boundary_gap = 3.50 st` vs. `6.11 st` (`p = 0.189`). Track AP answers are fixed independent templates rather than context-conditioned responses.

### B. Independent Real-Corpus Matched Exchanged-Answer Falsification (Public-Domain Mozart & Haydn Quartets)
Strict composition-level split: **125 Discovery movements (`n = 1,441` periods)** vs. **124 Untouched Independent Confirmation movements (`n = 1,514` periods)**, `500` stratum-matched (composer × mode × meter) exchanged-answer permutations:

| Q–A Coupling Observable | Discovery (`z`, `p`) | Independent Confirmation (`Genuine` vs. `Exchanged`, `z`, `p`) | Status |
|---|---|---|---|
| **Boundary Voice-Leading Gap (`st`, ↓)** | `+42.38σ`, `p=0.002` | `3.27` vs. `8.77 st` (**`+42.55σ`, `p=0.002`**) | **Confirmed** |
| **Varied Thematic Recall (same head, altered tail)** | `+45.25σ`, `p=0.002` | `4.23%` vs. `0.18%` (**`+38.07σ`, `p=0.002`**; `21×` verbatim!) | **Confirmed** |
| **Register Coherence (`st`, ↓)** | `+24.49σ`, `p=0.002` | `4.31` vs. `6.61 st` (**`+23.88σ`, `p=0.002`**) | **Confirmed** |
| **Breathing Pause → Pickup Anticipation** | `+14.83σ`, `p=0.002` | `3.70%` vs. `1.22%` (**`+10.69σ`, `p=0.002`**) | **Confirmed** |
| **Q–A Head Contour Echo (`cos`)** | `+8.07σ`, `p=0.002` | `+0.093` vs. `+0.004` (**`+7.16σ`, `p=0.002`**) | **Confirmed** |
| **Strict Fixed-Bar-4 V → Bar-8 I Cadence Pairing** | `+2.45σ`, `p=0.006` | `3.63%` vs. `3.42%` (**`+0.65σ`, `p=0.293`**) | **Falsified (Negative Finding)** |

*Interpretation of negative finding:* Fixed modulo-8 slicing washes out cadential Q–A pairing because real classical movements use asymmetric 5–10 bar phrases, elided cadences, and mid-movement modulations; true Q–A dependence lives strongly in **varied thematic recall (`+38σ`)**, **voice-leading continuity (`+43σ`)**, and **breath→pickup anticipation (`+11σ`)**.

### C. Universal `RecursiveSignedAutoseed` 4-Way Ablation on Real Independent Confirmation Quartets (`124` movements)

| Mode (Same Universal `engine.py`) | Confirmed Rules `(L0/L1/L2)` | Conf Bits Saved / Bar | Total Conf MDL Savings (`24` rules max) | Fresh Adversary AUROC (↓) |
|---|---:|---:|---:|---:|
| `nonrecursive_signed` (L0 only) | `10 / 0 / 0` | `0.2435` | `1775.0 b` (`9r`) | `0.987` |
| `negative_only` (recursive) | `5 / 43 / 0` | `0.3265` | `2263.6 b` (`24r`) | `0.966` |
| `positive_only` (recursive) | `5 / 36 / 19` | `0.5435` | `3923.6 b` (`24r`) | `0.853` |
| **`signed` (Full Recursive Signed)** | **`10 / 85 / 22`** | **`0.5481`** | **`3959.1 b` (`24r`)** | **`0.834`** |

Confirmed signed musical discoveries include positive bursts (`VIRTUOSO_BURST` lag 1/2/4, `SILENCE_REST` clustering `+19.7σ`, `conditional_motif_return` at `P=2,4,8`) AND strongly avoided negative transitions (`CHROM_INFLECTION ↛ TONIC_CALM_LOW` `-9.0σ`, `VIRTUOSO_BURST ↛ SILENCE_REST` `-9.2σ`, negative shoulders `DOM_TENSION_HIGH` `-9.2σ` and `TONIC_CADENCE` `-22.3σ`).

---

## 3. Open Walls (Handoff to Stronger Future Models)

### Wall 1: Movement-Level Non-Stationarity / Latent Regime Heterogeneity (`AdvAUC = 0.834` in Real Music)
- **Goal:** Drive fresh adversary AUROC on independent classical movements from `0.834` toward the empirical real-vs-real floor without losing interpretability.
- **Where I stopped:** Bigram (`4.26` vs. `4.28`) and trigram (`4.94` vs. `4.85`) entropies are nearly matched, but the fresh adversary still detects `marg_9` (`VIRTUOSO_BURST` `d = -0.43`) because a single pooled stationary model averages slow *Adagio* (`0%` virtuoso) and fast *Allegro* (`40%` virtuoso) movements together.
- **Clues toward a solution:** Adding a Level-3 piece-level regime/section state (or hierarchical Dirichlet-process mixture over `MDLResidualModel` weight vectors) lets each movement draw its own coherent tempo/texture regime.
- **Likely unlock:** Unsupervised Level-3 document/movement-level signed clustering feeding conditional offsets into Level-0/1/2 rules.
- **Smallest discriminating experiment:** Test a 2- or 3-regime mixture of `MDLResidualModel` (fit strictly on Discovery movements via EM/MDL) and check whether Confirmation NLL and `AdvAUC` drop cleanly below `0.70`.

### Wall 2: Asymmetric Phrase-Boundary Discovery & Continuous Phase-Clocking
- **Goal:** Recover true phrase boundaries and periodic phase clocks (`t mod P` in Suite 3; variable 4/5/6/8-bar phrases in real music) without hardcoding fixed modulo-8 slices.
- **Where I stopped:** Fixed 8-bar slicing missed real asymmetric cadential Q–A pairings (`+0.65σ`, falsified on Confirmation), and Suite 3's stationary model kept `AdvAUC = 0.959` because it lacked a `t mod 4` phase register.
- **Clues toward a solution:** Use discovered `SILENCE_REST` and `CADENCE` signed activation maps as **dynamic segmentation markers** to define variable-length phrase boundaries, then run Level-2 relational discovery *between segments* rather than fixed lags.
- **Likely unlock:** Event-triggered segmentation + variable-lag segment-to-segment signed Autoseed (`engine.py` Level-2 segment adapter).
- **Smallest discriminating experiment:** Segment Mozart/Haydn Confirmation movements at discovered `TONIC_CADENCE / DOM_HALF_CADENCE / SILENCE_REST` peaks and re-run the matched exchanged-answer test on `openQ -> closedA` cadence coupling.
