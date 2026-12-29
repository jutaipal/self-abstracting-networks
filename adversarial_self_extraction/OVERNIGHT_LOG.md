# Overnight Research Log — Adversarial Self-Extraction

**Start Time:** 2026-12-29 02:37 UTC  
**Branch:** `adversarial-self-extraction` (worktree `/home/agy/.gemini/antigravity-cli/scratch/san-adversarial-self-extraction`, branched from `origin/adversarial-self-abstractor` @ `80e9eff`; `main` untouched)  
**Hardware:** Linux 6.8.0 x86_64, 32 CPU cores (~24 free), 156 GiB RAM (133 GiB available), NVIDIA GeForce RTX 3060 (12 GB VRAM, CUDA 13.0, PyTorch 2.8.0+cu128).  

---

## 02:37–02:45 UTC — Reconnaissance, Prior-Art Review & Dataset Acquisition

### Literature & Repository Audit
Reviewed:
1. `jutaipal/autoseed_graph`: Huddinge-1 edit-neighborhood local maxima (`kmer_nd`, `graph_motifs`), calibrated shoulders (`shoulders=True`) for discovering rare patterns 1–2 edits from dominant peaks without subtracting/masking them, and structure-preserving null models.
2. `jutaipal/self-abstracting-networks` (`adversarial-self-abstractor`):
   - `GENERAL_LEARNING_PRINCIPLE.md`: two-part MDL $J(M) = L(M) + L(D \mid M)$, downward compression/refactoring, adversary blindness detection, zero-peeking forward generation, Batch EIG.
   - `THEORY_OPTIMALITY_AND_IRREDUCIBILITY.md` & `proofs/GenerativeResiduals.lean`: Lean 4 theorems showing (a) additive bloat, adversary blindness, and greedy reachability traps in 1-way loops; (b) Two-Triangle log-ratio identity, partition-function recoil/overshoot, **two-sided residual necessity** (one-sided positive weighting is provably blind to hallucinated/forbidden patterns), and bounded JS/softplus weights vs exploding density ratios.
   - `RECURSIVE_DISCOVERY_DESIGN.md` & `discovery_engine/`: progressive discriminator invention, negative-control calibration, historical critic regression bank, version-space hypothesis pools.
3. `jutaipal/self-abstracting-networks` (`particular-algorithm-objective`):
   - `PARTICULAR_ALGORITHM.md` & `particular/compression/README.md`: explicit prefix-free model length $m(a)$ + residual data length $r(a)$, **discovery upweighting vs natural-frequency refitting** (never carry discovery weights into parameter estimation), equivalence-class retention when $F_1 = F_2$ observationally, and active intervention selection.
4. `jutaipal/self-abstracting-networks` (`scale-hierarchy-autoseed`):
   - Track AC (`run_track_ac_symbolic_midi_mozart_beethoven.py`): De Bruijn suffix-prefix symbolic motif stitcher with negative-Autoseed taboo veto.
   - Track AH (`run_track_ah_full_asa_concert_piano.py`): 5-stage piano phrase generator.
   - **Critical provenance check:** Existing local `DCMLab/mozart_piano_sonatas` is based on the *Neue Mozart Ausgabe* (1955–2007), which is **NOT** $\ge 95$ years old! Therefore, for Benchmark 3 (Music), we acquired documented 19th-century public-domain editions via MuseData/CCARH Humdrum `**kern`:
     - **Mozart String Quartets** (`musedata/humdrum-mozart-quartets`): Breitkopf & Härtel *Alte Mozart-Ausgabe* (1881–1882, >144 years old).
     - **Haydn String Quartets** (`musedata/humdrum-haydn-quartets`): T. Trautwein Edition (Berlin, 1840–1843, >183 years old).
     - Both corpora have identical 4-voice string quartet instrumentation (Vln I, Vln II, Vla, Vc), eliminating instrumentation confounds.
5. **Omniglot** (`brendenlake/omniglot`): Downloading official `images_background`, `images_evaluation`, `strokes_background`, `strokes_evaluation` into external scratch directory `/home/agy/.gemini/antigravity-cli/scratch/omniglot_data`. Enforcing a strict programmatic firewall: discovery and model selection modules only receive paths to `images_*`; `strokes_*` is read exclusively inside the post-hoc hidden evaluator.

### Mathematical Assumptions & Core ASE Formulation
- **Interpretable Generative Model:** $P_M(x) = \frac{1}{Z(\theta)} P_0(x) \exp\!\big(\sum_{k=1}^K \theta_k \phi_k(x)\big)$ (or sequential/hierarchical autoregressive-tilted factorization with exact or importance-sampled $Z(\theta)$), where each rule $r_k = (\text{desc}_k, \phi_k, \text{polarity}_k \in \{+,-\})$ is explicit, human-readable, reusable, and priced with an explicit prefix-free description length $L(r_k)$ in bits.
- **Automatic Discriminative-to-Generative Bridge:**
  - Unrestricted neural discriminator $D_\omega$ estimates calibrated log-odds $s_\omega(x) = \log \frac{D_\omega(x)}{1-D_\omega(x)} \approx \log \frac{P_{\text{real}}(x)}{P_M(x)}$.
  - Two-sided bounded weights: $w_+(x) = \operatorname{softplus}(s_\omega(x))$ on real samples (missing/under-generated mechanisms), $w_-(x) = \operatorname{softplus}(-s_\omega(x))$ on generated samples (hallucinated/forbidden mechanisms).
  - Localized neural attributions $a_\omega(x; i)$ via Gradient$\times$Input + Leave-One-Site Occlusion pinpoint where in each observation the discriminator detects discrepancy.
  - Candidate rules are mined around high-attribution sites (Autoseed local-maxima + shoulders + non-local pairs + conditional context exceptions) and ranked by **exact 1st-order exponential-family Rao score** $\frac{N}{2\ln 2}\frac{(\hat{\mu}_{\text{real}} - \hat{\mu}_M)^2}{\widehat{\operatorname{Var}}_M + \epsilon} - L(r)$ combined with **discriminator-log-odds covariance** $|\operatorname{Cov}(s_\omega, \phi_r)|$.
  - **Feature Lifecycle:** Emerge (positive & negative), Fragment (bimodal residual split), Specialise (rare-context exception refinement), Merge (similar-weight structural generalization), Disappear (MDL pruning), plus bounded 2-step expand$\to$contract moves.
  - **Natural-Frequency Refit:** Discovery uses $(w_+, w_-)$; parameter fitting always uses unweighted natural `train` frequencies and exact contrastive/MLE optimization; acceptance is gated strictly on held-out `val` two-part MDL $L(M) + L(D_{\text{val}} \mid M)$ and discriminator regression checks.
  - **Discriminator Escalation & Power Calibration:** When $D^{(t)}$ approaches chance on `val`, escalate to a structurally stronger discriminator family; verify every fresh independent discriminator's power against deliberately defective generators and Real-vs-Real negative controls.

---

## 02:45–03:45 UTC — Core ASE Engine, Synthetic Worlds Suite & Scientific Diagnostics

### Engineering & Scientific Catches Logged
1. **OpenMP Thread-Contention Bottleneck (870× Fix):** `HistGradientBoostingClassifier` defaulted to 32 OpenMP threads and livelocked (~150s/fit) against a separate 6-core job running on the machine. Setting `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4` dropped GBDT fit time to `0.172s` (~870× speedup).
2. **Softmax Gauge-Equivalence Discovery (`recursive_grammar`):** When `bal_forbid_unmatched_close` and `bal_match_top` were both present in ground truth, omitting one was nearly invisible (`val_AUC = 0.51`) because shifting `base_logits[close]` by `-c` while adding `+c` to `bal_match_top` is algebraically identical to penalizing unmatched closes. After removing the duplicate from ground truth and omitting `bal_match_top`, ASE independently discovered the **exact negative gauge dual** (`bal_forbid_unmatched_close`), collapsing fresh independent max-AUROC from `0.981` to `0.525` (`-7.77 bits/seq` test NLL!).
3. **Exp 1C-v1 Observational Leakage Audit:** In our initial unphased `observational_equivalence` sampler (`exp1c_v1_unphased_archive.json`), `lag2_0_to_2` fired inside the spacer slot while `lag3_0_to_2` did not, breaking exact observational symmetry (`obs_MDL_gap = 47.8b`). Built `run_exact_obs_equiv.py` (Exp 1C-v2) with a strictly phased 4-slot block `[c_A, c_B, sep, outcome]` where `c_A == c_B` identically on observational data (`obs_MDL_gap = 0.000b`) while decoupling interventions `do(c_A != c_B)` uniquely identify the causal mechanism.
4. **Omniglot Pure-Image Skeleton Fragmentation Fix:** Initial Zhang–Suen skeletonization over-segmented smooth curves into 2–3px junction spurs (`stroke_count_mae = 2.88` on 16-char smoke check). Adding pure-image morphological spur pruning (1–2px) + smooth tangent-continuous path merging + top-down model-guided MAP parse selection (`infer_map_drawing_program`, strictly image-only) dropped smoke `stroke_count_mae` from `2.88` to `1.31` (`within-1 = 68.8%`, `order_concordance = 0.857`, `direction_cosine = 0.927`) with zero access to human strokes.

### Benchmark 1 (Synthetic Worlds) — Intermediate Results Checkpointed
- **Exp 1A (Deliberately Omitted Mechanism Proof, 4 worlds × 3 seeds, commit `8c1d1b6`):**
  - `recursive_grammar`: 100% functional recovery (50% exact ID + 100% gauge dual `forbid_unmatched_close`), fresh max-AUC `0.981 -> 0.525`, test NLL `52.55 -> 44.78b`.
  - `cellular_automaton`: 100% exact recovery (omitted Rule 110 stencil + rare 2-row exception), fresh max-AUC `0.881 -> 0.528`, test NLL `26.84 -> 22.91b`.
  - `interacting_dynamics`: 100% exact recovery (negative repulsion + rare burst), fresh max-AUC `0.800 -> 0.526`, test NLL `38.44 -> 35.09b`.
  - `hierarchical_rare_exception`: 100% exact recovery (distal lag-4 + ~0.8% rare exception), fresh max-AUC `0.886 -> 0.517`, test NLL `61.70 -> 57.97b`.
- **Exp 1B (From-Scratch A/B/C/D/E Comparison, 4 worlds × 3 seeds, commit `f02ce9d`):**
  - All discriminator power checks verified (`neg_ctrl_max_AUC ~ 0.52–0.55`, `defective_max_AUC = 0.997–1.000`).
  - `recursive_grammar`: D (`maxAUC=0.516, excessNLL=+0.009b, F1=1.00, rare=1.00, MDL=18,175b`) vs A (`0.993`), B (`0.991`), C (`0.997`), E Transformer (`0.848, +5.58b, MDL=576,317b`).
  - `cellular_automaton`: D (`maxAUC=0.621, excessNLL=+0.678b, F1=0.90, rare=0.67` — 2/3 seeds exact `1.00`, 1/3 seed missed rare 2-row exception) vs A (`0.875, rare=0.00`), B/C (`1.000`), E Transformer (`0.996, +13.44b`).
  - `interacting_dynamics`: D (`maxAUC=0.523, excessNLL=+0.005b, F1=0.90, rare=0.67, MDL=14,414b`; demonstrated live `emerge -> emerge_neg -> disappear` pruning of 3 superseded rules) vs A/B/C (`0.998–0.999`), E Transformer (`0.612, +2.42b`).
  - `hierarchical_rare_exception`: D (`maxAUC=0.515, excessNLL=+0.006b, F1=1.00, rare=1.00, MDL=23,364b`) vs A (`0.911`), B (`0.915`), C (`0.895`), E Transformer (`0.718, +2.53b`).
- **Exp 1D (Sweeps & Ablations):** Currently running (Noise `0.02/0.08/0.18` all `F1=1.00, rare=1.00`; Sample size `N=200` already `D_excessNLL=0.096b` vs `E_excessNLL=5.411b`).

---

## 04:05–05:50 UTC — Benchmarks 2 & 3, Step 6 Follow-Up Experiments & Audits

### Benchmark 1 Finalization (`bcb62f3`)
- **Exp 1C-v2 (Exact Observational Equivalence & EIG Intervention, 5 seeds):** Confirmed `obs_MDL_gap = 0.000000b`, `obs_maxAUC(M_A) = 0.515`, `obs_maxAUC(M_B) = 0.541`. ASE proposed the exact decoupling intervention `do(c_A=0, c_B=1)` on `5/5` seeds (`EIG = 0.405b` vs `0.000b` observational), achieving true causal mechanism identification of **86.0% @1 → 88.1% @2 → 96.8% @4 → 99.9% @8 queries** vs **50.5%** observational sampling.
- **Exp 1D (Sweeps & Ablations, 3 seeds):**
  - Noise sweep (`0.02, 0.08, 0.18`): `F1 = 1.00`, `rare = 1.00`, `maxAUC = 0.508–0.525` across all noise levels.
  - Sample-size sweep (`N = 200, 600, 1800`): ASE beat Transformer `E` by **56×–267×** in excess NLL (`0.096/0.012/0.003b` vs `5.411/3.345/0.801b`) while achieving `F1 = 0.96/1.00/1.00` and `rare = 1.00`.
  - Complexity sweep (`K = 2, 4, 6`): `F1 = 1.00` across all complexities (`L(M) = 86.9b -> 131.4b -> 147.3b`).
  - Ablations on `hierarchical_rare_exception`: removing two-sided residuals dropped negative-rule recall `1.00 -> 0.00` (`excessNLL = 0.201b`); removing fragmentation/specialisation dropped rare-exception recall `1.00 -> 0.00` (`excessNLL = 0.590b`).

### Benchmark 2: Omniglot Handwriting (`c27bba5`, 3 alphabet-grouped seeds, strict image/stroke firewall)
- **Diagnostic Pivot (Logged Failure → Fix):** Initial Gaussian-blur renderer (`ink_sigma=0.85`) let 2D CNN critics separate synthetic renders at `AUC = 1.000` purely from blur texture, and finite-difference L-BFGS took `~30s/fit`. Upgraded (`f94ec4a`) to supersampled crisp-nib rasterizer (`64×64 -> 32×32` bilinear downsample, dropping `Real vs Render(parsed_real)` ceiling to `0.598`) + vectorized analytical L-BFGS (`0.004s/fit`, 7,500× faster).
- **3-Seed Results (16 train / 6 val / 8 held-out evaluation alphabets; zero strokes seen during discovery/selection):**
  - `D_ASE` achieved lowest fresh independent `maxAUC` (`0.952 ± 0.007`, `neuralAUC = 0.949`) vs `A_BPL` (`0.956 ± 0.020`), `B_PixelMix` (`1.000`), `C_Autoseed2D` (`0.963 ± 0.009`), `D_no_neg` (`0.957 ± 0.008`), and `E_ConvVAE` (`1.000`, `MDL = 3.89M bits` vs ASE `107k bits`).
  - Automatically discovered interpretable rules: `+2.56 connected junction hub`, `+2.10 cross_mid`, `+1.51 t_junction`, `-1.77 dot_tick`, `-1.92 S==6`, `-1.13 S==5`.
  - **Post-hoc Hidden Human Stroke Recovery:** `count_MAE = 1.07` (`72.3%` within ±1 stroke, `35.4%` exact), `Chamfer = 2.25 px`, `stroke_IoU = 0.563`, `direction_agree = 86.1%` (`cos = +0.670`), `pairwise_order_concordance = 0.598` vs `0.513` random-order control.

### Benchmark 3: Mozart & Haydn Public-Domain String Quartets (`29ecc8e`, 3 quartet-grouped seeds)
- **Strict >=95-Year Provenance:** Mozart 82 mvts (100% Breitkopf & Härtel, 1881–1882); Haydn 182 mvts (100% 1772–1843 editions: Bremner, Pleyel, Offenbach, Richault, Trautwein; 27 Dover/Eulenburg movements excluded).
- **3-Seed Results (8-cycle ASE):**
  - Mozart: `D_ASE` beat `A` (preserved Track AC De Bruijn), `B` (Markov1), `C` (AutoseedNoRev), and `D_no_neg` on BOTH fresh `maxAUC` (`0.855 ± 0.017` vs `0.869 / 0.884 / 0.961 / 0.864`) AND Two-Part MDL (`29,217b`, `L=394b`, `16.7` rules vs `31,298 / 30,302 / 31,438 / 598,743b` for Transformer `E`).
  - Haydn: `D_ASE` beat `A, B, C, D_no_neg` on ALL metrics (`maxAUC = 0.874` vs `0.896 / 0.904 / 0.967 / 0.885`, `testNLL = 112.33b`, `MDL = 40,897b`, `L=460b`, `19.7` rules).
  - Transformer `E` achieved lower raw `maxAUC` (`0.734 / 0.746`) and `testNLL` (`108.89 / 109.61b`) at ~1,300× larger model description length (`570,496b`).
  - Discovered musicological rules: multi-scale thematic returns (`period = 2, 4, 6, 8, 12, 16`), chromatic-ornament stepwise resolution (`[chrom_orn -> stepDn_cons] => stepDn_cons`), forbidden unresolved chromatic ornaments (`chrom_orn => phrase_rest`, `chrom_orn => wide_leap`), and merged phrase-boundary articulation (`MERGED phrase_rest|cad_resol => phrase_rest`).
  - Composer-specific distinctions persisted (`mean AUROC = 0.661` vs `0.569` real single-phrase ceiling).

### Step 6 Targeted Follow-Ups & Falsified Hypotheses
- **6A (Stress-Test Ablations, 3 seeds):**
  - *Compression (`interacting_dynamics`):* `D_full` achieved `F1 = 1.00, Precision = 1.00, rules = 6, L(M) = 141b` (pruning 2.7 superseded rules/run), whereas `D_no_compression` bloated to `9.0` rules (`L = 197b`, `Precision = 0.682`, `F1 = 0.807`).
  - *Wildcard Merge (`merge_sibling_world`):* `D_with_merge` merged `(0,2)->3` and `(1,2)->3` on `3/3` seeds (`rules = 2`, `L = 65b`, `-30b` total MDL vs `D_no_compression` `rules = 4`, `L = 93b`).
  - *Escalation (`distal_escalation_test` — honest negative):* `D0_MLP` took full flattened 128D sequences (`init_AUC = 0.977`), so it was NOT blind to lag-7/period-8; demonstrating genuine adversary blindness requires a strictly local/linear `D0` on higher-order parity/XOR.
- **6B (Omniglot v2 Coordinate-Space Norm — Falsified Hypothesis):** Removing `_normalize_rendered_canvas` bitmap resampling broke the anti-aliasing match to real 105→32 downsampled PNGs, worsening renderer ceiling `0.598 -> 1.000` and `D_ASE_v2` `maxAUC` `0.952 -> 0.986`. Preserved v1 as superior; isolated remaining Omniglot wall to stroke-curve expressiveness.
- **6C (16-Cycle Extended Music ASE + 8-Phrase Passage Attribution, 2 seeds):** Extending to 16 cycles dropped fresh neural AUROC further to `0.644` (Haydn Seed 601, `28` rules, `L=609b`) and `0.686` (Mozart Seed 603, `18` rules, `L=421b`, exercising all 5 lifecycle ops), while 8-phrase passage composer persistence reached **`NN = 0.851–0.927`, `LR = 0.879–0.933`** (tracking real held-out Mozart-vs-Haydn passage ceiling `NN = 0.759–0.896`).

### Computational Costs Summary
- Total wall-clock GPU+CPU runtime across all suites: **~2.75 hours** on 1× RTX 3060 (12 GB VRAM) + 4 CPU threads (`Synthetic: 66 min`, `Exact Obs-Equiv: 1 min`, `Omniglot v1: 10 min`, `Music 8c: 33 min`, `Follow-ups 6A/6B/6C: 48 min`, unit tests & plotting: `< 2 min`). Zero cloud/purchased compute; `main` branch completely untouched.


---

## Phase 2 Log — Real `autoseed_graph` C-Core Integration & Open-Wall Resolution (10:31–12:00 UTC)

### 10:31–10:36 UTC — Direct `autoseed_graph` C-Core Bridge (`core/autoseed_graph_bridge.py`)
- Built and smoke-tested `core/autoseed_graph_bridge.py` directly wrapping the compiled C core of `jutaipal/autoseed_graph` (`fastmotifs.count_fragments`, `fastmotifs.local_maxima`, `fastmotifs.grow(..., shoulders=True)`, `fastmotifs.randomized`) and `kmer_nd` (`count_patches`, `local_maxima`).
- Added strictly linear bag-of-tokens critic `D0_LinearBag` (`core/discriminators.py`), causal `xor_lag`, Level-2 `motif_copy`, and `graph_triad` rules (`core/rule_ebm.py`), and raised bimodal fragmentation budget to `bimodal[:6]` (`core/engine.py`).
- Added unit tests in `tests/test_autoseed_graph_bridge.py` (all **5/5** pytest tests passing across `tests/`).

### 10:36–10:44 UTC — Phase 2A Synthetic Suite (`results/phase2/exp2a_phase2_synthetic_autoseed_graph.json`, `8.3 min`)
- **Exp 2A-1 (Sparse Labelled Directed Graph World, 3 seeds):** `D_ASE_AutoseedGraph` recovered the dominant Coherent FFL (`T->A, T->B, A->B`) on **3/3 seeds** (`maxAUC: 0.631 -> 0.561`, `excessNLL: +0.497b -> +0.152b`, `MDL: 19,156b -> 19,098b`), whereas one-shot `C_AutoseedGraph_OneShot` (`fm.grow` vs Maslov-Sneppen null) recovered **0/3**. Rare 1-edit shoulder & forbidden 3-cycle sat below the 28.5b MDL threshold at 16% sparse edge density.
- **Exp 2A-2 (2D CA + `autoseed_graph.kmer_nd` + `bimodal[:6]`, 3 seeds):** Resolved Wall 3 completely — **`F1 = 1.00`, `rare_recall = 1.00` on 3/3 seeds** (`maxAUC = 0.520`, `excessNLL = +0.0048b`).
- **Exp 2A-3 (True Adversary-Blindness Escalation on `xor_lag5_6`, 3 seeds):** Resolved Wall 4(a) completely — `D_locked_D0_LinearBag` remained mathematically blind (`cycle1 val_AUC = 0.465–0.531`, `F1 = 0.00`, `fresh_maxAUC = 1.000`, `excessNLL = +14.82b`), while `D_ASE_Escalate` escalated automatically and recovered the exact parity rule on **3/3 seeds** (`F1 = 1.00`, `fresh_maxAUC = 0.525`, `excessNLL = +0.002b`).

### 10:44–11:47 UTC — Phase 2B Music v2 (`results/phase2/exp2b_music_v2_graph_hier.json`, `62.5 min`)
- Exact same 3 quartet-grouped Mozart & Haydn splits (seeds 601–603), comparing one-shot `C_AutoseedGraph_OneShot` vs `D_ASE_v2_GraphHier` (`autoseed_graph` multi-scale score triads + Level-2 `motif_copy` phrase returns + 4-grams).
- **Mozart (3-seed mean):** `D_v2` (`L = 419b`, `18.0` rules) improved `testNLL` to **`110.74b`** (within `1.85b` of 570k-bit Transformer `108.89b`), dropped fresh `neuralAUC` to **`0.733`** (vs `D_v1 0.764`, `C_AG 0.938`), and achieved lowest overall Two-Part MDL (**`29,139b`**); tabular `maxAUC` remained `0.876`.
- **Haydn (3-seed mean):** `D_v2` (`L = 580b`, `25.7` rules) dropped `testNLL` by **−1.50 bits/phrase** (`112.33b -> 110.83b`, within `1.22b` of 570k-bit Transformer `109.61b`), dropped fresh `neuralAUC` to **`0.772`** (vs `D_v1 0.778`, `C_AG 0.956`), and achieved lowest overall Two-Part MDL (**`40,479b`**); `maxAUC = 0.871`.
- **8-Phrase Composer Persistence:** Real `NN = 0.719, LR = 0.631` vs `D_v2` **`NN = 0.869, LR = 0.922`**.
- **Critical scientific audit:** **6/6 runs** discovered and retained 3–4 Level-2 `motif_copy` phrase-return rules (`p=3,4,6,8,12`, `w = +0.63 to +1.41`) + `merged_ngram` classes + negative rules, whereas **0/6 runs** retained concrete lexicalized `graph_triad` rules under held-out MDL — showing parameterized relational hierarchy dominates concrete 3-symbol subgraphs on a 16-symbol stream.

### 11:47–11:51 UTC — Phase 2C Omniglot v3 (`results/phase2/exp2c_handwriting_v3_graph.json`, `3.9 min`)
- Enforced exact deterministic Monte Carlo `log Z` normalization (`256` base draws) on `GraphGuidedDrawingModel` so EBM stroke-graph tilting obeys valid Kraft/MDL codelengths; added `beta_pix = 0.08` calibrated MAP top-down stroke re-parsing for post-hoc hidden human stroke evaluation.
- **Calibrated MAP hidden stroke recovery improved across all 3 alphabet-grouped seeds:** stroke count MAE **`1.07 -> 0.963`**, exact count accuracy **`35.6% -> 38.1%`**, within-1 accuracy **`72.5% -> 76.3%`**, direction agreement **`86.3%`**, pairwise ordering concordance **`0.604` vs `0.546` random**.
- **Image realism & honest MDL audit:** `D_v3` achieved `maxAUC = 0.951` (beating `A_BPL 0.956` and `C_AG 0.956`), recovering `cross_mid (+)`, `t_junction (+)`, `has_junction_hub (+)`, `forbid_disconnected (-)`, `dot_tick (-)`; however, **0 lexicalized `stroke_graph_motif` rules survived exact MC-normalized MDL** across 30 diverse scripts, confirming Wall 1 is continuous global multi-stroke geometry rather than discrete attachment syntax.

### 11:51–11:56 UTC — Exp 2A-1b Moderate-Density Labelled Graph Follow-Up (`results/phase2/exp2a1b_dense_labelled_graph.json`, `4.4 min`)
- Tested moderate edge density (`p(none)=42%, p(+)=31%, p(-)=27%`, `N_val=300`) so all 3 planted motifs sit above 28.5b MDL.
- On Seed 823, `D_ASE_AutoseedGraph` recovered the **negative forbidden 3-cycle (`A+B, B+C, C-A`, `w = -3.33`)** (`maxAUC: 0.689 -> 0.592`, `excessNLL: +1.182b -> +0.675b`, `MDL: 33,746b -> 33,643b`), while positive-only one-shot `C_AG` remained `0/3`.
- Crucially, after Cycle 1 added the 1st-order `A-[+]->B` boost, the 2D adjacency image CNNs (`D1–D4`) dropped to `val_AUC = 0.517–0.549` even while tabular motif critics still detected `maxAUC = 0.68–0.71` — pinpointing the need for a **permutation-equivariant GNN discriminator** on dense graphs (recorded as Wall 5).

### 11:56–12:00 UTC — Figure 5, Visual Audit & Report Finalization
- Generated and visually audited `figures/fig5_phase2_autoseed_graph.png` (caught and fixed an apples-to-oranges Music neural-vs-max AUC comparison and label overlaps before finalizing).
- Total cumulative local compute (Phase 1 + Phase 2): **~4.1 hours** on 1× RTX 3060 + 4 CPU threads. Zero purchased compute; `main` untouched.


---

## Phase 3 Log — Cross-Thread 4th-Domain Transfer & Recursive Self-Abstraction of Best Models (12:36–14:05 UTC)

### 12:36–12:50 UTC — Cross-Thread Handoff & 4th-Domain Validation (`autoseed-text-detect`, conv `c5532feb`)
- Audited sibling threads and sent ASE handoff note (`/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect/ASE_CONTRIBUTION_NOTE.md`) to the AI text detection thread (`c5532feb`) plus Level-2 `motif_copy` note to the guitar/music thread (`5543c501`).
- The AI-text-detect thread independently tested our unmodified 16-symbol ASE engine on their `Qwen/Qwen2.5-0.5B` probability-dynamics trajectories (`dyn_seqs`, `V=16, L=64`) in 2m55s (`autoseed-text-detect/results/ase_dynamics_log.txt`):
  - **Zero-AI One-Class Pre-GPT Human ASE Grammar (4 rules, 166 bits, zero AI examples):** `Rule Chi2` hit **`0.8542`** HC3 medicine, **`0.7720`** finance, **`0.7371`** HC3 In-Domain (+3.3 to +9.7 pts over continuous `Autoseed-Anomaly`), and two-sided typicality eliminated every `<0.50` inversion across all 11 benchmarks (lifting unseen non-RLHF `mpt` from `0.291` to **`0.6293`**).
  - **Paired ASE LLR (6–7 rules, ~310 bits) vs one-shot `kmer_nd`:** **+12.1 to +15.1 pts** across HC3 In-Domain (`0.8258 -> 0.9622`), RAID Held-Out (`0.7552 -> 0.9064`), zero-shot HC3->RAID (`0.9201`), unseen `mpt-chat` (`0.6964 -> 0.8164`), `gpt2` (`0.6600 -> 0.7558`), and GPT-4 paraphrases (`0.5409 -> 0.6569`), while fixing their live creative paragraph genre-shift flip.

### 12:50–12:55 UTC — Phase 3B Dense Labelled Graph + `D5_GraphMPNN2WL` (`results/phase3/exp3b_dense_graph_gnn2wl.json`, `3.3 min`)
- Added permutation-equivariant directed multi-relational 2-WL GNN critic (`GraphMPNN2WL` in `core/discriminators.py`, verified exact permutation invariance to `1e-5` in `tests/test_phase3_self_abstraction.py`) + `k=2 -> k=3` rule-lifting self-abstraction.
- On the exact same 3 moderate-density graph seeds (821–823): jumped from Phase 2 2D CNN (`F1=0.13`, `0/3` FFL, `excessNLL=+0.884b`, `maxAUC=0.661`) to **`F1 = 0.57`**, **`3/3` (100%) Coherent FFL**, **`excessNLL = +0.540b`**, **`MDL = 33,625b` (−97b)**, **`maxAUC = 0.636`** — with Seed 823 recovering **BOTH Coherent FFL (+) AND Forbidden 3-Cycle (-) simultaneously (`F1 = 0.80`, `maxAUC = 0.549`, `excessNLL = +0.247b`)**.

### 12:55–13:46 UTC — Phase 3A Recursive Self-Abstraction of Best Music Models (`results/phase3/exp3a_music_v3_self_abstracted.json`, `50.7 min`)
- Warm-started Stage-2 ASE directly from converged Phase 2B `D_v2` rules on all 3 quartet-grouped Mozart & Haydn seeds, adding universal/token `run_cap`, `macro_chain`, `phase_token`, and functional meta-class merging (`core/self_abstraction.py`).
- **Haydn (3-seed mean, improved every metric):** `testNLL: 110.83b -> 110.56b` (now within **0.95 bits/phrase** of the 570k-bit Causal Transformer `109.61b` at **638 bits = 895× smaller**), `MDL: 40,479b -> 40,439b` (−40b), `neuralAUC: 0.769 -> 0.744`, `maxAUC: 0.871 -> 0.870`. Automatically discovered universal `run_cap` (`any tok x4 => inhibit`, `w = -1.01 / -1.08`, 2/3 seeds) and functional meta-class merges (3/3 seeds).
- **Mozart (3-seed mean):** `testNLL: 110.74b -> 110.64b`, `MDL: 29,139b -> 29,133b` (lowest overall Two-Part MDL); `neuralAUC` traded `0.737 -> 0.763` (improved `0.735 -> 0.699` on Seed 601).
- **8-Phrase Mozart-vs-Haydn Composer Persistence:** increased to **`NN = 0.886 / LR = 0.936`** (up from `0.869 / 0.922`, vs Real `0.718 / 0.631`).

### 13:46–14:02 UTC — Phase 3C Omniglot v4 Spatial-Layout Self-Abstraction (`results/phase3/exp3c_omniglot_v4_spatial_layout.json`, `15.5 min`)
- Warm-started from `D_v3` and self-abstracted continuous character-frame spatial-layout rules (`layout_centered`, `layout_bbox_fill`, etc., strictly image-only, exact MC `log Z` normalization + 48b frame prior accounting).
- **3/3 seeds automatically discovered the same 2 spatial-layout meta-rules** (`centered +1.67`, `bbox_fill +1.34`), cutting held-out Two-Part MDL by **−402 bits** (`107,145b -> 106,744b`, best overall Omniglot MDL) with hidden human stroke recovery at `MAE = 0.961`, `exact = 38.2%`, `within-1 = 76.3%`, `order = 0.606`.
- **Honest Wall 1 falsification:** Post-hoc affine box rescaling slightly worsened 2D CNN realism (`maxAUC: 0.952 -> 0.962`) by stretching single quadratic Bézier arcs — narrowing Wall 1 cleanly to **per-stroke multi-segment cubic/S-curve motor geometry** rather than global bounding-box scaling.
- Cumulative local compute across Phases 1–3: **~5.25 hours** on 1× RTX 3060 + 4 CPU threads; **8/8** pytest tests passing; `main` untouched.
