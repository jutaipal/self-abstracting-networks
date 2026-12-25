# Future Research Directions & Hard Mathematical Bottlenecks (2026-12-25)

## Authorship, Model Signature, and Provenance

| Field | Value |
|---|---|
| Date | `2026-12-25` (`22:28 UTC`) |
| Assistant | Antigravity |
| Model variant | Not reported to agent runtime *(not reconstructed per `AGENTS.md`)* |
| Reasoning level | Not reported to agent runtime *(not reconstructed per `AGENTS.md`)* |
| Research branch | `roadmap` (branched from `main` at `7817d17c4eb0e2bb57706774417afc214b034a32`) |
| Companion repo inspected | `jutaipal/TFin3D` (`main` at `4553998`, plus remote branches through `admc3-fiberseq` at `8ad93f0`) |
| Scope | Strategic review, prioritized research directions, flagship-branch architecture, and escalation map for hard mathematical bottlenecks. |

> **Epistemic note:** Demonstrated results below are taken directly from inspected repository artifacts on the named branches. All roadmap items, architectural compositions, and mathematical escalations are proposals / hypotheses, not established results.

---

## 1. Current State Diagnosis

### Demonstrated strengths across `self-abstracting-networks` and `TFin3D`
- **Experimental hygiene:** Permuted-label nulls caught the `rare_strong_ap` artifact on `pwm500-v2-feedback-results`; four-cell GAME VEP scorecards separate aggregate `seq_r` from 1-bp SNV calibration and neutral clutter; negative results are retained.
- **Real-data traction at the `TFin3D` + `SAN` intersection:**
  - `TFin3D@admc3-fiberseq`: on 800 held-out 500-bp GM12878 `chr20` Fiber-seq windows, each physical layer — 1D two-zone nucleosome (`+0.00277`, `z = +7.25`), 3D `1KX5` `C=10` crystal nucleosome (`+0.00355`, `z = +4.09`), 5-base `mC/GomC`, and `.admc3` dinucleotides — produces a statistically significant gain in base-pair `m6A` Pearson `r` (reaching `0.6125`).
  - `TFin3D@pfmc2-footprint`: 3D Boltzmann structural priors achieve strong zero-shot unseen-pair generalization (`Unseen R² = 0.809` frozen / `0.745` anchored vs `0.347` for an unconstrained PWM-CNN at `N = 200`).
  - `SAN@genint-pfmc2-cnn-recovery`: from a black-box dilated CNN (`test r = 0.972`, zero motif/3D priors) anchored by 4 `TFin3D` beacons, attribution + 2nd-order spacing–orientation epistasis recovers `8/8` PFMs (`r = 0.962`), hidden TFs' 3D poses (`0.32 bp`, `12.5°`, `1.6 Å` MAE; zero `180°` flips), and downstream steric clashes (`AUROC = 0.998`), while a coherence gate (`fit_r >= 0.50`) rejects additive CNNs (`fit_r = 0.105`).
  - `SAN@intermediate-dimensionality`: variable projection on leashed features plus residualising a free block against `span([1, Φ, ∂Φ/∂θ])` on unlabelled sequences directly addresses collapse of revisable supplied features.
  - `SAN@neutral-pair-invariance` & `SAN@vep-footprint-baselines`: neutral-pair invariance (`λ = 10` reduces `neut_rms` by `−48.8%` while improving `seq_r` by `+5.1%`) and piecewise-smooth search-floor + finite TF reservoir physics (`ReLU(exp(a) - exp(τ_ns))`) directly attack CLT background clutter.

### Core bottlenecks
1. **Branch fragmentation** (~85 branches in `self-abstracting-networks`, 8 in `TFin3D`): the strongest mechanisms live on separate branches and have not been composed or evaluated jointly.
2. **`PWM500 v2` rare-strong floor (`0/192` fits):** On `pwm500-v2-feedback-results`, no arm recovered a single rare strong mechanism (`rare_strong_found_spec95 = 0`) at `N = 4,096` or `16,384`; displacement noise from co-active background motifs drowns gradient/feedback discovery.
3. **Under-identified de novo 3D geometry without anchors:** On `vep-3d-steric-clutter`, cold-start steric competition fails without `within_max` warmup, de novo cross-TF 3D angle recovery is weak (`r ≈ 0.07`), and single-layer `M = 48` still trails 2-layer CNNs on raw yeast (`−9.5%`) and 628-motif `PWM500` (`−38%`).
4. **Track 2 real-data gap for self-abstraction & CNN-to-PFMC2 inversion:** Structural rewrite / wake-sleep wins remain mostly synthetic or small-scale, and `genint-PFMC2` inversion has not yet been tested on real biological CNNs.

---

## 2. Prioritized Future Directions (Proposals)

### Priority 1 — Compose the winning physics + hybrid-learning stack into one flagship architecture
Unify the four mechanisms that already show clear signal, and test them on real biological benchmarks via the four-cell GAME scorecard:
1. **Leashed biophysical core:** `TFin3D` `.admc3` / `.pfmc2` v0.4 motifs + `SearchFloorReservoirC10Net` (`ReLU(exp(a) - exp(τ_ns))` search floor + finite TF reservoir) + `C=10` 3D steric + two-zone `1KX5` nucleosome layer.
2. **Residual-orthogonal free block (`intermediate-dimensionality`):** A free CNN/interaction branch residualised against `span([1, Φ, ∂Φ/∂θ])` on unlabelled sequences so it captures uncatalogued mechanisms without collapsing or stealing gradient from revisable supplied features.
3. **VEP regularisation (`neutral-pair-invariance`):** Add the neutral-pair invariance penalty (`λ ≈ 10` operating knee).
4. **Evaluation:** Real GM12878 Fiber-seq, Agarwal/Sahu MPRA/STARR-seq, and DREAM yeast vs. strong 2-layer / dilated CNNs at matched capacity (`M = 128–628` on GPU), reporting overall error, rare-case error, 1-bp SNV calibration, neutral clutter, compute, and memory.

### Priority 2 — Track 2 real-data test of `genint-PFMC2` / `.admc2` CNN inversion
Run the attribution + 2nd-order spacing–orientation epistasis inverter on real-data sequence CNNs (e.g., BPNet / ChromBPNet / ProCapNet / Malinois, or the GM12878 Fiber-seq / Agarwal CNNs):
- Anchor with Tier-1 `TFin3D` beacons and test out-of-sample recovery of **held-out crystal 3D poses** (Tier-1/2 `TFin3D`) and **known composite dimers** (Jolma 2015 CAP-SELEX).
- Retain the post-fit coherence gate (`fit_r >= 0.50`) and shuffled-spacing controls to guard against sequence-composition artifacts.

### Priority 3 — Break the `PWM500 v2` displacement-noise wall
Directly test whether combining:
- piecewise-smooth search-floor thresholding (`τ_ns`) to silence weak background hits,
- iterative orthogonal residual peeling (variable projection on confirmed strong motifs before residual scanning), and
- motif-level variance reduction (stratifying or conditioning on co-active strong motifs)

lifts `rare_strong_found_spec95` above `0/192` at `N = 4,096` and `16,384`, while pairing with an analytical SNR bound (Section 4.5) to separate information-theoretic impossibility from optimization failure.

### Priority 4 — Expand `TFin3D` coverage to C2H2 zinc fingers and bent DNA
- Populate Tier-4 AlphaFold 3 `.cif` complexes for the 97 reserved C2H2-ZF motifs.
- Extend `dna_motif_vector.py` / `steric_kernel.py` beyond a straight B-DNA axis to support local helical-axis bending (important for SOX, TBP, HNF4A, and nucleosome-edge pioneer factors).

### Priority 5 — Consolidate into clean flagship branches (cross-repo strategy)
**Recommendation on flagship branches ("Should we do flagship branch for both?"):**
**Yes — one flagship branch per repository, with strict separation of concerns and pinned cross-repo commits (no code duplication):**
- **`TFin3D` flagship branch (e.g., `flagship-biophysics`):** Houses the unified, pure-NumPy + differentiable PyTorch **structural & biophysical library** — tiered `.pfmc2`/`.admc2`/`.admc3` atlas, 3D steric + `1KX5` nucleosome kernels, differentiable Boltzmann / search-floor / transfer-matrix occupancy layers, and Fiber-seq / CAP-SELEX structural validation. No generic neural-architecture search or self-abstraction code.
- **`self-abstracting-networks` flagship branch (e.g., `flagship-unified`):** Imports/pins `TFin3D@flagship-biophysics` by commit SHA and houses the unified **learning, self-abstraction, and GAME evaluation stack** — leashed biophysical core + tangent-residualised free block + neutral-pair invariance + reversible matrix/feature edits + `genint-PFMC2` CNN inverter + four-cell native/HTTP GAME benchmarks (Track 1 toy + Track 2 PWM500/real expression).

This preserves `TFin3D`'s clean domain boundary (documented in `TFin3D/README.md`) while eliminating the 85-branch fragmentation in `self-abstracting-networks` and keeping `main` clean on both repositories until milestones are verified.

---

## 3. Hard Mathematical Bottlenecks & Recommended Stronger Models / Tools

The following five problems are at research-level mathematical difficulty where single-pass consumer coding prompts risk subtle proof gaps or heuristic shortcuts.

| # | Hard Mathematical Problem | Why It Is Hard | Recommended Model & Formal/Symbolic Tool Stack |
|---|---|---|---|
| **1** | **Valid post-selection / adaptive inference for reversible graph edits** (`formal-fog-theory`, `aggressive-ick-evidence`) | Iteratively proposing, splitting, pooling, and reverting features on finite samples invalidates classical p-values and AIC/BIC; naive sample-splitting sacrifices rare-mechanism power. Requires e-values / anytime-valid testing, data thinning, or selective-inference conditioning sets. | **OpenAI GPT-5.4 Pro / o3-pro (max reasoning)** or **Gemini 3.1 Pro Deep Think** for derivation; cross-check across two independent model families; formalize core lemmas in **Lean 4 + Mathlib** (extending `formal-fog-theory`). |
| **2** | **Exact polynomial-time 1D statistical mechanics for 3D steric + nucleosome + finite-reservoir Boltzmann occupancy** (`pfmc2-boltzmann-pytorch`, `vep-footprint-baselines`) | Exact $2^K$ partition functions do not scale, while local mean-field approximations distort cooperative vs. clash gradients. Because 3D steric clashes on B-DNA have bounded axial range $R$, an exact **1D transfer-matrix / dynamic-programming partition function** (differentiable log-sum-exp forward–backward + Lagrange multiplier for finite TF reservoir $N_k$) is exact in $O(L)$ without mean-field bias. | **Claude Opus 4.6/5 (extended thinking)** or **GPT-5.4 Pro** to derive exact transfer-matrix & saddle-point reservoir gradients; verify symbolically in **SymPy** and numerically against exact $2^K$ enumeration for small $K$. |
| **3** | **Identifiability & gauge-symmetry breaking of de novo 3D poses from scalar activity** (`vep-3d-steric-clutter` vs `genint-pfmc2-cnn-recovery`) | Recovering `(z, φ, r)` from pairwise epistasis alone is a helical phase-retrieval / distance-geometry problem with global gauge symmetries (chirality flip, azimuthal rotation, axial shift) and local minima. Determining minimal anchor sets and globally convergent relaxations is non-trivial algebraic geometry. | **Gemini 3.1 Pro Deep Think** or **OpenAI GPT-5.4 Pro / o3-pro** for the gauge-group / identifiability theorem; **Macaulay2 / SymPy** for symbolic Jacobian rank of pairwise clash distances; **spectral / SDP relaxation** over $SO(2) \times \mathbb{R}$ instead of cold-start SGD. |
| **4** | **Automatic coordinated rewrites & anchor-preserving paths in high-dimensional overlapping PWMs** (`REACHABILITY_TRAP`, `ANCHOR_PATHS`) | The 2×2 trap proof is exact, but constructing *automatic* non-local subspace jumps in unknown neural graphs without an oracle proposal is open non-convex optimization theory (Hessian/saddle-escape geometry, tangent-bundle projections, e-graphs). | **Gemini 3.1 Pro Deep Think** or **o3-pro** for second-order / tangent-bundle rewrite proposals; **Lean 4** for Lyapunov / anchor-preservation inequalities; **egg (e-graphs)** or **Z3** for discrete algebraic graph rewrites. |
| **5** | **Minimax / displacement-noise detection frontier for $M = 500+$ co-active motifs** (`pwm500-v2-feedback-results`) | Separating information-theoretic impossibility (SNR below minimax threshold given $N$, $M$, and co-active background variance) from optimization failure (fixable by peeling / search-floor) requires sharp high-dimensional regression / compressed-sensing asymptotics. | **GPT-5.4 Pro / o3-pro** or **Gemini 3.1 Pro Deep Think** to derive the sharp SNR / sample-complexity frontier; validate empirically against synthetic phase-transition sweeps. |

### Operational guideline for model escalation
- **Code, refactoring, experiment runners, TSV audits:** standard coding agents (Claude Sonnet/Opus, Gemini Pro, GPT-5.x).
- **New proofs, minimax bounds, identifiability theorems, statistical-mechanics derivations:** escalate to **max-reasoning / Deep Think / Pro-tier** models, require **independent verification by a second model family**, and ground-truth check with **Lean 4** (for proofs) or **SymPy + exact small-$K$ brute force** (for physics and gradients).
