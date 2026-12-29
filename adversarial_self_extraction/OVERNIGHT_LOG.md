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
