# Mission: Meta-Self-Abstractor — Discovering Minimal-Loop Self-Abstracting Networks

> **Objective:** Turn the `adversarial-self-abstractor` discovery loop (`Portfolio -> Falsify -> Residual-Audit -> Compose -> Compress`) onto `self-abstracting-networks` itself to discover **other kinds of self-abstracting networks** that:
> 1. **Abstract from within the graph** (endogenous self-abstraction during training, zero domain priors, no external LLM).
> 2. **Inject features with minimal damage** (integrate supplied/discovered priors without destroying exception revision, rare novel mechanisms, or 1-bp SNV calibration).
> 3. **Combine features-first with end-to-end** in the spirit of `adversarial-self-abstractor`.
> 4. **Compress the loop itself to a minimum** ($L(\mathcal{A})$ — fewest moving parts, auxiliary networks, outer cycles, and wall-clock cost).

> **Scope & Non-Novelty Notice:** All mathematical ingredients (MDL, $L_0$/group-sparse gating, lateral inhibition, residual boosting/peeling, stop-gradient orthogonality, wake–sleep re-seeding) are established prior art. We seek empirically verified, minimal-loop integrations that advance the 3D Pareto frontier on locked benchmarks, retaining honest negative results.

---

## 1. The 3D Pareto Objective (Not Just Single-Metric $R^2$)

Every candidate self-abstracting network family $\mathcal{A}$ is evaluated across **four locked metrics** on zero-leakage splits:

1. **Predictive & Probabilistic Fidelity:** Held-out Gaussian NLL (proper scoring rule) and $R^2$.
2. **Interventional & Rare-Mechanism Fidelity:**
   - Rare-mechanism interventional recovery (`rare_r`, `rare_rec`),
   - 1-bp SNV calibration (`snv_r`) and neutral-flank false-positive clutter (`clutter`),
   - Corrupted-prior exception recovery (`exc_r`) & null-prior rejection (`null_leak`),
   - Unseen combinatorial extrapolation (unseen double mutants on real Protein DMS).
3. **Model Compression $L(M)$:** Effective active primitives/filters (`eff_K`) and estimated parameter bit-length (two-part MDL proxy: active non-zero parameter count & bits + residual NLL bits).
4. **Loop Compression $L(\mathcal{A})$:** Explicit structural complexity of the learning loop itself:
   - $K_{\text{loop}}$: number of distinct algorithmic loop primitives beyond standard SGD,
   - $S_{\text{outer}}$: number of outer re-training / extraction passes,
   - $N_{\text{aux}}$: number of auxiliary neural networks trained (e.g., separate `f_BB` / `r_BB` / `G_E2E`),
   - Wall-clock training time (seconds).

A candidate **compresses the loop** when it matches or beats a heavyweight multi-model loop (like `A4_Mini_Adversarial_Loop`) with strictly smaller $(K_{\text{loop}}, S_{\text{outer}}, N_{\text{aux}})$ while maintaining or improving NLL, rare/interventional fidelity, and $L(M)$.

---

## 2. Locked Meta-Train vs. Cold Cross-Modality Meta-Test Protocol

To prevent overfitting architectures to synthetic toy rules (adaptive-validation bias):

- **Track M1 (Meta-Train — Abstract from Within, Zero Priors):**
  - 80-bp DNA sequences ($N_{\text{train}}=4000, N_{\text{val}}=1000, N_{\text{test}}=1500$, 3 seeds).
  - 16 degenerate PWMs with Zipf power-law frequencies (4 abundant + 6 medium + **6 rare** at 2–4% prevalence), 2 pairwise epistatic interactions, and 2 correlated neutral GC/dinucleotide decoy flanks.
  - Tests de novo rare recovery, 1-bp SNV calibration, neutral-flank clutter, and internal model compression.
- **Track M2 (Meta-Train — Minimal-Damage Feature Injection):**
  - 80-bp DNA with 10 supplied prior PWMs (**6 accurate**, **2 corrupted exceptions** with mutated consensus/flank, **2 null decoys** with zero effect) + **6 completely hidden novel motifs** (4 rare).
  - Tests whether prior injection boosts accuracy without sabotaging exception repair, null rejection, or novel rare discovery.
- **Track M3 (Real Biological DNA — DREAM Official Yeast Promoters, Sample-Starved $N=8{,}000$):**
  - Uniform reservoir sample of real 110-bp yeast promoters (`dream_official/train.txt`, `val.txt`), canonical-RC split, zero leakage. Tests real-world sequence-to-expression + sample efficiency.
- **Track M4 (LOCKED COLD CROSS-MODALITY META-TEST — Real Human Protein DMS `GRB2_HUMAN_Faure_2021`):**
  - 56-aa human GRB2 C-SH3 combinatorial DMS (`879` singles + `4,400` doubles train; `1,355` val; `2,400` unseen doubles test; 20-AA alphabet, no RC).
  - **Never used during Meta-Round 1–2 architecture design or hyperparameter tuning.** Evaluated cold at the end to verify that the discovered minimal-loop self-abstracting principle transfers across modalities.
