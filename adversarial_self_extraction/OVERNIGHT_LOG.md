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
