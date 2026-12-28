# Self-Abstracting Networks & Generalized Autoseed — Research Summary Deck

*One slide per research direction across `self-abstracting-networks` (`connectome-extension`, `scale-hierarchy-autoseed`, `origin/art`, `autoseed-math-lean4`) and `reasoning_helper`.*  
*Companion PDF presentation:* [`REPO_ADVANCES_SLIDES.pdf`](REPO_ADVANCES_SLIDES.pdf)

---

## Slide 1 — Mission & Core Unifying Idea
**Self-Abstracting Networks & Generalized Autoseed: From 1D DNA to Brains, Vision, Algorithms, Anomalies, Chemistry & Lean 4 Proofs**

- **Core Principle:** Instead of memorizing raw inputs with overparameterized black boxes, compare observed structure against an **exact structural null** (phase-scrambled, degree-rewired, Markov, or FQW fiber) to extract strictly statistically falsified **excess patterns** (*Positive Autoseed*) and **forbidden depleted holes / negative shoulders** (*Autoseed-Anomaly*).
- **Active Research Branches:**
  - `connectome-extension` — Biological connectomes, FlyWire signed circuits & parallel-slope shoulders.
  - `scale-hierarchy-autoseed` — Hierarchical graphs, continuous vision, universal 4-modality recursion, `autoseed_algo`, `Autoseed-Anomaly`, and Chemical Autoseed.
  - `origin/art` — 18 framing-ready `2400×2400 @ 300 DPI` zero-NN & EvoFlow prints + visual forensics.
  - `autoseed-math-lean4` — 31 formally verified theorems in Lean `4.16.0` + Mathlib (0 `sorry`, 0 `admit`).

---

## Slide 2 — Direction 1: Biological Connectomes & Parallel-Slope Discovery (`connectome-extension`)
- **Exact C Ownership + Multiplicative Parallel-Slope Squares:** Evaluates all positive-excess subgraphs via local multiplicative squares (`pred = b·c/d`) with Orbit-Stabilizer flank guards — removing the old 128-candidate cap without constructing the full motif graph.
- **Signed Adult FlyWire & Larval Drosophila:** Discovers independently enriched excitatory/inhibitory circuits across larval Drosophila, adult FlyWire, *C. elegans*, and matched trained ANNs.
- **Scaling Beyond Small Motifs:** Exact and fuzzy recursive growth extends discovery up to 16+ neuron circuits with out-of-sample left/right hemisphere validation.
- **Exhaustive Synthetic Validation:** Stress-tested against overlapping common + rare planted circuits, edge dropout, pure nulls, and macOS/Linux CI.
- **Figure:** `connectome/run/v016_flywire/flywire_signed_summary.png`

---

## Slide 3 — Direction 2: Hierarchical Scale-Invariant Graphs — Brains vs. Silicon CPUs (Track A)
- **Recursive RG Graph Autoseed:** Iteratively discovers statistically enriched motifs against degree-preserving nulls, contracts non-overlapping instances into typed super-nodes, and re-runs Autoseed at level $\ell+1$.
- **Silicon CPUs (ISCAS-85 Netlists `c432–c6288`):** Reveal deep, crisp multi-level compositional hierarchy (gates → half/full adders → carry-ripple chains in `c6288`), completely absent in degree-matched rewired controls.
- **Biological Connectomes:** Exhibit rich Level-1/Level-2 motif diversity (recurrent & parallel circuits) with shallower rigid tree depth — reflecting evolutionary fault tolerance and reuse.
- **Figure:** `scale_hierarchy/track_a_results/track_a_cpu_vs_brain.png`

---

## Slide 4 — Direction 3: Smooth Continuous Vision Autoseed & Visual Forensics (Tracks B–N, R)
- **Continuous Hypersphere Discovery (`MM-MWS-AS`):** Lifts Autoseed to zero-NN rotation-invariant 2nd-order Morlet Wavelet Scattering (`RI-MWS`) calibrated against 2D FFT phase-scrambled nulls.
- **Visual Forensics Caught a Real Confounder (Track N):** Inspecting generated art triggered a causal JPEG audit — ruling out Q-table shortcuts (`AUC = 0.49`) while catching a hidden `j=0` blur cliff (`0.81 → 0.47`), cured via de-blocking + codec-matched null.
- **Zero-Homology Scaling (`N = 100..2,400`, `795` Unseen Breeds):** `MM-MWS-AS` (`17` sup + `380` unsup = `397` params) beats `241k` CNN at `N = 100`, halves Sphynx and `90°`-rotation catastrophic errors at `N = 2,400`, rescues PGD transfer attacks (`0.57` vs `0.00`), and gives orthogonal Gray-Box Helper gains (`4.5% → 2.7%` cat err).
- **Honest Limit:** Flat 1-level scattering plateaued near `~0.70` clean AUC vs CNN `0.84` at `N = 2,400`, motivating Track V's recursive hierarchy + `FG_MASK`.
- **Figure:** `scale_hierarchy/track_n_results/track_n_compression_audit.png`

---

## Slide 5 — Direction 4: Null-Subtracted Excess Art & EvoFlow Blueprint Diffusion (`origin/art`, Tracks M, P–U)
- **Pure Mathematical Excess Inversion (Prints 7–16):** Synthesizes images strictly from random noise with **zero photographs and zero neural weights**: *Platonic Excess Cat* (unseen RGB-CNN `P = 0.997`), *Platonic Excess Human* (emergent luminous face, `P = 0.700`), individual differential portraits (*Serena, Koizumi, Rumsfeld*, `3/3` zero-NN ID; `83.5%` vs CNN `61.2%`), and *Excess Mona Lisa* & *Vermeer* (`71.8×` ultramarine turban).
- **4-Domain Oriented EvoFlow (Prints 17–18):** Conditional Rectified Flow Matching on `27`-ch zero-NN oriented blueprints (`20` Autoseed modes + `4` oriented `S1` + `3` color) across `2,400` Cats/Dogs/Humans/Flowers achieves `D_AI = 0.569` realism and `r = 0.934` fidelity.
- **Paired Counterfactual Falsification:** Editing blueprint modes under shared noise `x_0` (`Delete Fur`, `Outer Botanical Clutter`) confirmed `1.8×–2.65×` smaller logit shocks for `MM-MWS-AS` than `241k` CNN.
- **Gallery:** `origin/art` (`18` prints @ `2400×2400`, 300 DPI).

---

## Slide 6 — Direction 5: Universal Recursive Multi-Level Autoseed + Zero-Box `FG_MASK` (Tracks V–W)
- **Gauge-Covariant Recursion (`V1 → V2 → V4 → IT`) + Zero-Box `FG_MASK`:** Combines exact `SO(2)` radial-vs-tangential curvature + circular ring harmonics against tile-shuffled nulls (`191` sup params = `1,262×` lower than `241k` CNN).
- **2D Vision Breakthrough:** Smashes flat MWS's `0.700` ceiling to `0.757` (`RM-Helper = 0.847` beats CNN `0.843` at `N = 2,400`); **beats `241k` CNN outright on `100` hairless Sphynx (`0.795` vs `0.783`, `13×` lower cat err `0.5%` vs `6.5%`)** and `90°` rotation (`+7.3` pts).
- **Adaptive White-Box EoT-PGD:** Under micro-saccade smoothing + instability gate, slashes adaptive white-box catastrophic error **`11.7×`** at `ε = 0.02` (`6.2%` vs Smoothed CNN `72.5%`).
- **4-Modality Proof With One Unchanged Core:** 1D cluttered streams (`0.639 → 0.924`, `87.3%` localization); Continuous Graphs (`1.000` Real Brain vs CPU); `2D+t` Video (`0.553` static → **`1.000`**, beating `3D-CNN 0.999`, `6.1 px` 12-frame zero-box tracking).
- **Figure:** `scale_hierarchy/track_w_results/track_w_universal_modalities_and_fixes.png`

---

## Slide 7 — Direction 6: `autoseed_algo` & the Epistemic Matrix of False Knowns (Track O + `reasoning_helper`)
- **Equivalence + Strict Graph Compression:** FQW semantic quotient collapses `205 → 139` canonical operator DAGs; strict downward graph-MDL gate ($\Delta L_{\text{graph}} > 0$, saving `1,072` bits) rejects `19/19` incompressible $n=1$ programs.
- **FQW Fiber Null & Rarity Priority:** Projecting finite-quotient fibers to longer programs removes simplicity-bias distractors; Phase-B rarity scoring prioritizes rare deep compressors over exhausted common idioms.
- **Zero-Homology Meta-Benchmark (Track O):** Recovers `3/3` rare deep compressors (`66.7%` unseen rare recovery at `B = 2`, `56×` faster than flat FQW), cuts T2 fog catastrophic error `3×` vs frequency priors (`4.2%` vs `12.5%`), with `0%` negative transfer.
- **Epistemic Matrix (`reasoning_helper`):** Formalises the `4 × 2` Epistemic–Ontological Matrix spotlighting **1F False Knowns** (confident overabstractions) and **2F Tacit False Shortcuts** (`EPISTEMIC_MATRIX.md`).
- **Figure:** `scale_hierarchy/track_o_results/track_o_autoseed_algo.png`

---

## Slide 8 — Direction 7: `Autoseed-Anomaly` — Depleted Anti-Motifs & Negative Shoulders (Tracks X–Y)
- **Interior Craters Where Standard Detectors Fail:** `Mahalanobis` (`0.02`), `IsoForest` (`0.05`), and `KDE` (`0.14`) are blind to holes inside dense clusters; `Autoseed-Anomaly` hits **`0.999–1.000`** on interior craters & flank negative shoulders with **`0%` pure-null FPR**.
- **Real *E. coli* K-12 Discovery (`4.64 Mb`, `0` FPs on `3 Mb` Markov Null):** Blindly rediscovers VSP `CTAG` (`10.4×`) & AvrII `CCTAGG` (`41.2×`), plus **5 real biological Pure Negative Shoulders (`5/5 = 100%` OOS replicated on held-out `1.64 Mb`)** — notably **`CTGCAG` (`PstI` restriction site** hidden inside hyper-abundant Leu/Gln codons, only `1.26×` vs null yet `z_sh = 15.4`) and **`TATAAT` (canonical `-10` Pribnow Box promoter** purged from coding regions, `z_sh = 9.9`)!
- **Real-World Utility & Honest Boundary:** Trained ONLY on *E. coli*, flags lytic Phage T7 (`0.996`) & T4 (`0.983`) while exposing temperate Lambda host mimicry; decodes Drosophila broadcast-hub anti-motifs (`10.6×`); wins on strictly acyclic CPU Trojans (`0.869`); honestly finds `0` interior holes in Wisconsin Breast Cancer biopsies (`Full 0.947` vs `OCSVM 0.970`, confirming outer-tail detectors suffice there).
- **Figure:** `scale_hierarchy/track_y_results/track_y_real_world_anomalies.png`

---

## Slide 9 — Direction 8: Positive & Negative Chemical Autoseed in Drug Discovery (Track Z)
- **Size-Matched Exact Morgan Subgraph Discovery (`0` Pure-Null FPs):** Comparing `1,248` FDA-approved drugs vs. `40,449` size-matched NCI screening molecules (`R = 29`, `FWER ≤ 0.05`) discovers **`25` enriched drug scaffolds** (steroid enones `15.7×`, iodinated aromatics `7.1×`, aryl ethers `3.1×`) and **`41` depleted anti-motifs**.
- **Rediscovers Textbook Toxicophores Without Static-Rule Bias:** Blindly finds thioureas `C(N)(N)=S` (`39.1×` depleted), imines `N=C` (`40.5×`), sulfenates `OS` (`38.5×`), thiocarbonyls `S=C` (`14.0×`), and aryl-vinyls (`12.4×`) — separating FDA-tolerated steroid enones that static `PAINS+BRENK` blindly flag (`68.7%`)! *(Honestly catches HIV-library ribose-nucleoside bias too.)*
- **Practical Screening & Zero-Shot Toxicity:**
  - Held-out FDA vs. NCI screening AUC = **`0.766`** (`AS-Neg = 0.726`), crushing `PAINS+BRENK` (`0.626`), `QED` (`0.554`), and one-class ECFP4 ML (`0.25–0.32`).
  - Zero-shot `ClinTox` clinical-trial failure (`0.565`, beating `PAINS+BRENK 0.531` & one-class ML; supervised ceiling `0.813`) and zero-shot NIH Tox21 (`0.548`, beating `QED 0.491` & one-class ML).
- **Figure:** `scale_hierarchy/track_z_results/track_z_chemical_autoseed.png`

---

## Slide 10 — Direction 9: Mathematical Foundations & Zero-`sorry` Lean 4 Formalisation (`autoseed-math-lean4`)
- **31 Substantive Theorems Formally Verified in Lean `4.16.0` + Mathlib `v4.16.0`:** **0 `sorry`, 0 `admit`, 0 custom axioms** (audited via `VerifyAxioms.lean`).
- **Refuting Naive `(S, D)` Shoulders:** Completes `(S, D)` to an exact 7-way partition, proves pure Gaussians trigger both `posShoulder` & `negShoulder` and every exponential skirt triggers `negShoulder`, and proves Autoseed's multiplicative square `a·d - b·c` vanishes identically on separable product skirts.
- **Sharp $C^{1,1}$ Identifiability & Mechanism Ambiguity:** Proves $|D_{h_1,h_2}(b+\eta)| \le \frac{K h_1 h_2}{2} + 2\varepsilon$ under weakest $K$-Lipschitz $b'$, exact sharpness, impossibility below $Kh^2 + 4\varepsilon$, and formal non-identifiability of center enrichment vs. neighbour depletion (`rejection ≠ mechanism`).
- **Generalisation & Exact Adaptive FWER:** Proves irregular-grid slope leakage vs. barycentric cancellation, 2D saddle invisibility to isotropic Laplacians, recursive mean-pooling signal erasure, exact finite-sample exchangeable FWER (`≤ α` under arbitrary ties & adaptive search), $R \ge \lceil 1/\alpha \rceil - 1$, and that silent fallbacks destroy FWER (`100%`).
- **Figure:** `lean4_autoseed/theory_verification_figure.png`

---

## Slide 11 — Grand Synthesis, Honest Limits & References
- **Unified Mathematical Functor:** $\mathcal{A}_\ell : \big(F^{(\ell)} \text{ on } (\Omega_\ell, G_\ell),\; \mathcal{N}_\ell\big) \mapsto \big(\mathcal{M}^{(+)}_\ell \cup \mathcal{M}^{(-)}_\ell,\; F^{(\ell+1)},\; W_{\text{FG}}^{(\ell)}\big)$ unifying 1D DNA, Graphs/Brains/CPUs, Molecules, 2D Vision, `2D+t` Video, and Algorithms.
- **Where It Wins:** Structured hierarchies, forbidden-hole / negative-shoulder discovery (`0%` pure-null FPR), extreme OOD & catastrophic error (`3×–13×` lower), interpretable zero-shot screening, and orthogonal Gray-Box Helper lift.
- **Honest Limits:** Large-$N$ clean grayscale vision gap (`0.757` vs CNN `0.843`), adaptive white-box EoT-PGD ranking AUC, unimodal outer-tail clinical data, and target-specific clinical pharmacology.

### Selected References
1. Nitta, Jolma, Ukkonen, Taipale et al. (2015), *eLife* 4:e04837 (*Autoseed*).
2. Milo, Shen-Orr, Alon et al. (2002), *Science* 298:824 (*Network Motifs & Anti-Motifs*).
3. Winding et al. (2023), *Science*; Dorkenwald et al. (2024), *Nature* (*Drosophila & FlyWire Connectomes*).
4. Bruna & Mallat (2013), *IEEE TPAMI* 35:1872 (*Wavelet Scattering Networks*).
5. Lindeberg (1998), *IJCV* 30:79; Chaudhuri & Marron (1999), *JASA* 94:807 (*SiZer*); Genovese et al. (2014), *Ann. Stat.* 42:1511.
6. Hampikian & Andersen (2007), *PSB* (*Nullomers*); Brenk et al. (2008), *ChemMedChem*; Baell & Holloway (2010), *J. Med. Chem.* (*PAINS*); Wu et al. (2018), *Chem. Sci.* (*MoleculeNet*).

---
*Signed: Jussi Taipale & Antigravity — December 2026 — https://github.com/jutaipal/self-abstracting-networks*
