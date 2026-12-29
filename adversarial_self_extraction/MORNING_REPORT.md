# Morning Report — Adversarial Self-Extraction (ASE)

**Date:** 2026-12-29 (02:37–06:00 UTC)  
**Branch:** `adversarial-self-extraction` (worktree `/home/agy/.gemini/antigravity-cli/scratch/san-adversarial-self-extraction`; `main` untouched)  
**Hardware:** Local 1× NVIDIA GeForce RTX 3060 (12 GB VRAM) + 4 CPU threads (`~2.75 h` total experiment compute, zero purchased compute)  
**Scope Notice:** No claims of theoretical novelty or breakthroughs are made here. Every core ingredient (MDL, exponential-family tilting, Huddinge-1 Autoseed, Bayesian Program Learning, EIG experimental design, adversarial density-ratio estimation) builds on established prior art and prior branches of `jutaipal/self-abstracting-networks` and `jutaipal/autoseed_graph`. Results are submitted for independent evaluation.

---

## Executive Summary

We implemented a single, **domain-agnostic Adversarial Self-Extraction (ASE) core engine** (`adversarial_self_extraction/core/`) strictly separated from thin domain representation adapters (`domains/synthetic.py`, `domains/handwriting.py`, `domains/music.py`). Across every cycle, an unrestricted PyTorch neural discriminator (with an automatic 5-level escalation ladder `MLP -> LocalCNN -> DilatedResNet -> Transformer -> PairwiseHybrid` and historical regression bank) distinguishes real observations from forward-generated samples of the current interpretable model. Bounded two-sided log-odds weights ($w_+, w_-$) and localized neural Gradient$\times$Input site attributions automatically drive candidate rule synthesis (both overrepresented and underrepresented patterns), scored by exponential-family Rao MDL gain and discriminator log-odds covariance, fitted strictly at **natural frequencies**, and gated on held-out **Two-Part MDL** $L(M) + L(D_{\text{val}} \mid M)$ across all five feature lifecycle operations (**emerge**, **fragment/specialise**, **merge**, **disappear**).

---

## 1. What Worked

### A. Synthetic Worlds (Priority #1 — `results/synthetic/`, Fig. 1)
All discriminator power checks passed (`Real_A vs Real_B` negative control `0.519–0.555`; deliberately defective generator `0.997–1.000`).

1. **Deliberately Omitted Mechanism Recovery Proof (Exp 1A, 4 worlds × 3 seeds):** Starting from models missing 2 hidden mechanisms (identity, type, and polarity hidden from ASE), ASE achieved **100% functional recovery across all 4 world families** (`100%` exact ID match on `cellular_automaton`, `interacting_dynamics`, and `hierarchical_rare_exception`; `50%` exact ID + `100%` exact softmax gauge dual `bal_forbid_unmatched_close` on `recursive_grammar`), collapsing fresh independent max-AUROC from **`0.800–0.981` down to `0.517–0.528`**.
2. **From-Scratch A/B/C/D/E Comparison (Exp 1B, 4 worlds × 3 seeds, starting from empty `rules = 0`):**

| World Family | A: Domain | B: Markov1 | C: Autoseed (No Rev.) | **D: ASE (Ours)** | E: Causal Transformer |
|---|---:|---:|---:|---:|---:|
| **Recursive Grammar** (`maxAUC` / `F1` / `MDL`) | 0.993 / 0.17 / 23.4k | 0.991 / 0.00 / 23.2k | 0.997 / 0.09 / 24.4k | **0.516 / 1.00 / 18.2k** (`+0.009b`) | 0.848 / 0.00 / 576k |
| **Cellular Automaton** (`maxAUC` / `F1` / `MDL`) | 0.875 / 0.92 / 10.8k | 1.000 / 0.00 / 19.2k | 1.000 / 0.00 / 19.2k | **0.621 / 0.90 / 9.7k** (`rare=0.67`) | 0.996 / 0.00 / 579k |
| **Interacting Dynamics** (`maxAUC` / `F1` / `MDL`) | 0.998 / 0.00 / 22.7k | 0.999 / 0.00 / 22.6k | 0.999 / 0.00 / 22.9k | **0.523 / 0.90 / 14.4k** (`+0.005b`) | 0.612 / 0.00 / 573k |
| **Hierarchical Rare Exc.** (`maxAUC` / `F1` / `MDL`) | 0.911 / 0.00 / 25.6k | 0.915 / 0.00 / 25.6k | 0.895 / 0.19 / 25.2k | **0.515 / 1.00 / 23.4k** (`rare=1.00`) | 0.718 / 0.00 / 581k |

3. **Exact Observational Equivalence & Active EIG Intervention (Exp 1C-v2, 5 seeds):** On a strictly confounded block world (`obs_MDL_gap = 0.000000b`, fresh `obs_maxAUC = 0.515 / 0.541`), ASE detected structural equivalence and proposed the exact decoupling intervention `do(c_A=0, c_B=1)` on **`5/5` seeds** (`EIG = 0.405b` vs `0.000b` observational), achieving **`86.0% @1 -> 96.8% @4 -> 99.9% @8` causal identification** vs **`50.5%`** for confounded observational sampling.
4. **Sweeps & Core Ablations (Exp 1D & Follow-Up 6A, 3 seeds):**
   - Maintained `F1 = 1.00, rare = 1.00` across noise `0.02–0.18` and complexity `K = 2–6`.
   - At `N = 200` samples, ASE achieved `0.096b` excess NLL (`F1 = 0.96, rare = 1.00`) vs `5.411b` for Transformer `E` (**56× better sample efficiency**; **267× better at `N = 1800`**).
   - **Ablations cleanly isolated each mechanism:** disabling two-sided residuals dropped forbidden-rule recall `1.00 -> 0.00`; disabling `specialise` dropped rare-exception recall `1.00 -> 0.00`; disabling `disappear` bloated `interacting_dynamics` from `6 -> 9` rules (`Precision: 1.00 -> 0.68`); `merge` compressed Huddinge-1 sibling rules on `3/3` seeds (`L(M): 93b -> 65b`, `-30b` total MDL).

### B. Omniglot Handwriting (`results/handwriting/`, Fig. 2)
Strict programmatic firewall verified by pytest: discovery and model selection saw **only** finished `32×32` images across alphabet-grouped splits (16 train / 6 val / 8 held-out evaluation alphabets); `strokes_evaluation/` was accessed solely in post-hoc evaluation on frozen models.
- **Lowest Fresh Independent Discrimination & Compact MDL:** `D_ASE` achieved **`maxAUC = 0.952 ± 0.007`** (`neuralAUC = 0.949`, `L(M) = 272b`, `MDL = 107.1k bits`, `copy = 0.003`), outperforming `A_BPL` (`0.956 ± 0.020`), `C_Autoseed2D` (`0.963 ± 0.009`), `D_no_neg` (`0.957`), `B_PixelMix` (`1.000`, `MDL = 152k`), and `E_ConvVAE` (`1.000`, `MDL = 3.89M bits` — 36× larger MDL).
- **Interpretable Rules Extracted Automatically:** `+2.56 connected junction hub`, `+2.10 cross_mid`, `+1.51 t_junction`, `-1.77 dot_tick`, `-1.92 S==6`, `-1.13 S==5`.
- **Post-Hoc Hidden Human Stroke Recovery (Zero Strokes Seen):** Recovered **`72.3%` within-1 human stroke count** (`MAE = 1.07`, `35.4%` exact), **`2.25 px` matched-stroke Chamfer distance** (`IoU = 0.563`), **`86.1%` stroke direction agreement** (`cos = +0.670`), and **`0.598` pairwise ordering concordance** (vs `0.513` random-order control).

### C. Mozart & Haydn Public-Domain String Quartets (`results/music/`, Fig. 3)
Verified 100% $\ge 95$-year-old public-domain editions: **Mozart** 82 mvts (Breitkopf & Härtel, 1881–1882) and **Haydn** 182 mvts (Bremner 1772, Pleyel 1801, Offenbach 1807, Richault 1820s–40s, Trautwein 1840–43; 27 Dover/Eulenburg movements explicitly excluded). Quartet-level grouped splits (zero movement leakage). Existing Track AC De Bruijn stitcher preserved intact as Baseline A.
- **Outperforms A, B, C, and D_no_neg on Both Composers (3 seeds, 8 cycles):**
  - **Mozart:** `D_ASE` **`maxAUC = 0.855 ± 0.017`** & **`MDL = 29,217b`** (`L = 394b`, `16.7` rules) vs `A_TrackAC` (`0.869 / 31,298b`), `B_Markov1` (`0.884 / 30,302b`), `C_Autoseed` (`0.961 / 31,438b`), `E_Transformer` (`0.734 / 598,743b`).
  - **Haydn:** `D_ASE` **`maxAUC = 0.874 ± 0.010`**, `testNLL = 112.33b`, **`MDL = 40,897b`** (`L = 460b`, `19.7` rules) vs `A_TrackAC` (`0.896 / 42,618b`), `B_Markov1` (`0.904 / 42,154b`), `C_Autoseed` (`0.967 / 43,984b`), `E_Transformer` (`0.746 / 609,955b`).
- **16-Cycle Extended Scaling & Composer Identity Persistence (Follow-Up 6C):** Extending ASE to 16 cycles exercised **all 5 lifecycle operations** (`emerge`, `emerge_neg`, `specialise`, `merge`, `disappear`), driving fresh neural AUROC down to **`0.644`** (Haydn Seed 601, `28` rules, `L = 609b`) and **`0.686`** (Mozart Seed 603, `18` rules, `L = 421b`), while **8-phrase passage composer attribution** (frozen classifiers trained strictly on real quartets) persisted at **`NN = 0.851–0.927, LR = 0.879–0.933`** (matching the real held-out Mozart-vs-Haydn passage ceiling `NN = 0.759–0.896`).
- **Musicologically Interpretable Rules Discovered:** Multi-scale thematic returns (`period = 2, 4, 6, 8, 12, 16`), chromatic-ornament resolution (`[chrom_orn -> stepDn_cons] => stepDn_cons`), forbidden unresolved chromatic ornaments (`chrom_orn => phrase_rest`, `chrom_orn => wide_leap`), and merged phrase-boundary articulation (`MERGED phrase_rest|cad_resol => phrase_rest`).

---

## 2. What Failed or Was Falsified

1. **Omniglot Gaussian-Blur Renderer (v0) & Coordinate-Space Norm Hypothesis (6B — Falsified):** Our initial Gaussian-blur renderer let 2D CNN critics cheat at `AUC = 1.000`; upgrading to matched `64×64 -> 32×32` supersampling lowered the renderer ceiling to `0.598`. However, our follow-up hypothesis (6B: removing post-render bitmap normalization to prevent stroke thickening) was **falsified** (`ceiling: 0.598 -> 1.000`, `D_ASE_v2 maxAUC: 0.952 -> 0.986`) because it broke the grayscale anti-aliasing spectrum match to downsampled Omniglot PNGs.
2. **Initial Unphased Observational-Equivalence World (Exp 1C-v1):** Unphased `lag-2` vs `lag-3` leaked a `47.8b` observational gap through the spacer slot; archived as `exp1c_v1_unphased_archive.json` and replaced by exact phased block confounding (`0.000000b` gap) in Exp 1C-v2.
3. **Escalation Blindness Test on `D0_MLP` (6A-2):** Because `D0_MLP` ingested full flattened 128D sequences, it was already non-linear and non-local (`init_AUC = 0.977`), so locking at `D0` did not fail on lag-7/period-8; demonstrating genuine adversary blindness requires a strictly linear/local Level-0 critic on higher-order parity/XOR.
4. **One Seed Missed Rare Exception on `cellular_automaton` From Scratch:** `1/3` seeds (`201`) in Exp 1B stopped before specializing the rare 2-row CA exception (`maxAUC = 0.82`), whereas `2/3` seeds and `3/3` seeds in Exp 1A hit exact `100%` recovery.

---

## 3. What Remains Unidentified / Open Walls

Detailed in [`OPEN_WALLS.md`](OPEN_WALLS.md):
1. **Omniglot generative fidelity gap (`0.952` vs `0.598` ceiling) & top-down parse invariance:** Quadratic Béziers lack compound cubic/S-curve motor expressiveness, and bottom-up skeleton pixel likelihood (`~450b`) currently dominates program prior bits (`~25b`) during MAP stroke parsing, leaving A/C/D tied on hidden human stroke metrics (`1.07 MAE, 0.598 order`). Also, ~40% of human stroke temporal ordering remains genuinely underdetermined from finished static images alone.
2. **Music residual gap to Transformer (`~0.86 maxAUC / ~111.5b` vs `0.74 / 109.2b`):** Single-melody-plus-tension tokenization omits explicit tonal key/harmony states, independent 4-voice cello counterpoint, and Level-2 hierarchical non-terminal phrase chunking.
3. **Undirected / non-causal global potentials:** Our exact causal rule model requires an ordering; extending exact MDL gating to undirected global potentials requires certified AIS/SNIS partition-function bounds.

---

## 4. Recommended Next Experiment

**Highest-leverage next experiment:** **Two-Level Hierarchical Phrase Grammar + Explicit 2-Voice Counterpoint on Mozart & Haydn Quartets** (or **Wake–Sleep Compositional Cubic-Spline Stroke Inference on Omniglot**).

Specifically, on **Music** (where the signal-to-noise and 16-cycle scaling trajectory are sharpest):
- Add a **Level-2 Phrase-Chunk Abstraction Operator** to the domain-agnostic core (promoting recurring discovered 3–4-token motifs into reusable higher-level non-terminals so ASE can express 4-bar antecedent–consequent periods and transposed sequences in ~25 bits) plus **joint Vln1 + Cello bass counterpoint** tokens on the exact same 18th/19th-century Mozart & Haydn splits.
- **Falsifiable success criterion:** Close at least half of the remaining held-out NLL and fresh `maxAUC` gap to the 570k-bit Causal Transformer (`maxAUC < 0.79`, `testNLL < 110.2b`) at `< 1,200` model bits while maintaining `>= 0.85` 8-phrase Mozart-vs-Haydn composer persistence.

---

## 5. Artifacts & Reproducibility Index

- Core domain-agnostic engine: [`core/interfaces.py`](core/interfaces.py), [`core/discriminators.py`](core/discriminators.py), [`core/residuals.py`](core/residuals.py), [`core/lifecycle.py`](core/lifecycle.py), [`core/engine.py`](core/engine.py), [`core/rule_ebm.py`](core/rule_ebm.py), [`core/evaluation.py`](core/evaluation.py)
- Domain adapters: [`domains/synthetic.py`](domains/synthetic.py), [`domains/handwriting.py`](domains/handwriting.py), [`domains/music.py`](domains/music.py)
- Provenance & logs: [`DATA_MANIFEST.json`](DATA_MANIFEST.json), [`PROMPTS.md`](PROMPTS.md), [`OVERNIGHT_LOG.md`](OVERNIGHT_LOG.md), [`OPEN_WALLS.md`](OPEN_WALLS.md)
- Raw JSON results & seeds: `results/synthetic/`, `results/handwriting/`, `results/music/`, `results/followups/`
- Figures (300 DPI): [`figures/fig1_synthetic_worlds.png`](figures/fig1_synthetic_worlds.png), [`figures/fig2_omniglot_handwriting.png`](figures/fig2_omniglot_handwriting.png), [`figures/fig3_mozart_haydn_music.png`](figures/fig3_mozart_haydn_music.png), [`figures/fig4_cross_domain_summary.png`](figures/fig4_cross_domain_summary.png)
- Tests: `tests/test_core_engine.py`, `tests/test_domains_and_firewall.py`
