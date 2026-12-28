# Meta-Theory Across Our Repositories & Mission Statements for the Hard Problems

> **Purpose:** Synthesize what is **already proved cleanly** across our repositories (`reasoning_helper`, `self-abstracting-networks`, `motifscan`, `TFin3D`, `autoseed_graph`, `protein_dms`), separate those **solved foundations** from the **genuinely hard open frontiers**, and emit four concrete, falsifiable **Mission Statements** for the hard parts—ready for dedicated branches or stronger future models (per `AGENTS.md`).
>
> **Scope & non-novelty notice:** All underlying mathematical concepts (MDL, Kolmogorov incompressibility, convex interpolation, strict concavity, version-space strong inference, PAC-Bayes/prequential coding, Levin search, wake–sleep library learning, Singular Learning Theory / Watanabe RLCT, SQ hardness, and Bayesian EIG) are established prior art. Our contribution is their **unification across our specific repos** and **31 pure Lean 4.37.1 machine-checked theorems** (`0` external dependencies, `0` `sorry`, `0` warnings).

---

## 1. The Unified Meta-Architecture Across Our Repositories

```
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │  OUTER EXPERIMENTAL LOOP  (jutaipal/reasoning_helper)                        │
  │  • Wide parallel batches strictly beat narrow Popperian wedges under ANY     │
  │    strictly concave information gain (wedge_never_optimal_any_concave_I)     │
  │  • Minimizes cycle + assay cost: alpha * R + beta * B                        │
  │  • Breaks observational equivalence via interventional Batch EIG queries     │
  └───────────────────────────────────┬──────────────────────────────────────────┘
                                      │  wide data (X, Y) + interventional assays
                                      ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │  INNER COMPRESSION & DISCOVERY LOOP  (self-abstracting-networks / BASA)      │
  │  • Portfolio -> Expand (adversary r_BB + direct residual) -> Compress (MDL)  │
  │  • Wormhole parallel bridges remove convex loss barriers; MDL + masked FT    │
  │    crosses discrete complexity reachability traps                            │
  │  • Adaptive selection guard prevents validation overfitting across rounds    │
  └───────────────────────────────────┬──────────────────────────────────────────┘
                                      │  soft revisable priors (+1 escape bit)
                                      ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │  HIGH-INFORMATION SOFT BIOPHYSICAL PRIORS  (motifscan / TFin3D / protein_dms)│
  │  • DNA: genint-syntax PWMs/ADMs, Ising J_AB, spacing/ori, TSS, .pfmc2 3D     │
  │  • Protein: AA-physics + 2/3-state Boltzmann folding/binding + PDB contacts  │
  │  • Always soft (+residual escape hatch) so priors help when valid & never    │
  │    cause Bitter-Lesson catastrophe when violated                             │
  └──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Part I — The Solved Foundations (31 Compiler-Verified Lean 4.37.1 Theorems)

Verified in [`proofs/AdversarialSelfAbstractor.lean`](proofs/AdversarialSelfAbstractor.lean) (**19 theorems**) and [`proofs/MetaLearningTheory.lean`](proofs/MetaLearningTheory.lean) (**12 theorems**):

| Theoretical Law | Lean 4 Proof(s) | What Fog It Clears |
|---|---|---|
| **Basic 1-way ASA is NOT optimal** | `basic_asa_additive_bloat`, `basic_asa_adversary_blindness`, `basic_asa_greedy_reachability_trap` | Explains *why* emptying an adversary alone can bloat models, miss masked signals, or get stuck at local traps. |
| **Bidirectional ASA (BASA) IS conditionally MDL-optimal & terminating** | `basa_terminates_wellfounded`, `basa_optimal_compression`, `escalated_adversary_breaks_blindness`, `minimal_sufficient_quotient_lower_bound` | Proves that explicit MDL + adversary escalation/direct residual + bounded `Expand → Contract` terminates at a minimal sufficient model. |
| **All 4 BASA loop pieces are irreducible in general — and collapse ONLY in 4 exact special cases** | `irreducible_{iteration,adversary,bidirectional,interventions}` paired with `collapse_to_{oneshot,static_basis,oneway,observational}` | Gives exact necessary-and-sufficient criteria for when a domain simplifies (e.g., Domainome 1-shot additivity vs. GRB2-SH3 multi-step folding+pruning+multi-assay). |
| **Soft-Prior Integration Law (resolving Sutton's *Bitter Lesson*)** | `soft_prior_strictly_wins_when_valid`, `rigid_prior_catastrophic_failure`, `soft_prior_avoids_catastrophe` | Proves rigid priors fail catastrophically when violated, whereas soft revisable priors strictly win when informative and pay $\le 1$ bit regret otherwise. |
| **Wormhole Convex-Loss Bridge** | `wormhole_midpoint_loss_no_barrier` | Proves parallel graph interpolation (`(F+G)/2`) has zero squared-loss barrier—so every true reachability trap in `RESEARCH_SUMMARY.md` is a *complexity* barrier $L(M)$, never a prediction-loss barrier. |
| **Concave Wide-Batch Dominance** | `strictly_concave_equal_split_strictly_wins`, `wide_batch_plus_basa_dominates_uncombined` | Bridges `reasoning_helper`'s wide-batch theorem directly into BASA Batch EIG & orthogonal feature allocation. |
| **Adaptive Selection Guard vs. Noise Bloat** | `adaptive_selection_bit_guard`, `adaptive_guard_bounds_accepted_steps`, `uncalibrated_greedy_accumulates_noise_bloat` | Proves an explicit per-round selection margin caps total accepted rounds at $J(M_0)/(\text{selBits}+1)$, whereas zero-margin gating accumulates arbitrary noise bloat. |
| **Amortized Library Transfer vs. Negative Transfer** | `library_amortization_strict_gain`, `library_negative_transfer_counterexample` | Proves exact bit condition for pooling a shared library $\mathcal{L}$ across $T$ tasks—and why $\mathcal{L}$ must stay soft and revisable. |
| **Physicality of Compressibility & Proposer Bottleneck** | `pigeonhole_incompressibility`, `proposer_verifier_asymmetry` | Proves $k < X$ is an empirical property of nature (not a mathematical tautology) and isolates **Proposer search** (not verification!) as the true computational wall. |
| **Complexity–EIG Duality & Singular Overcounting** | `eig_telescopes_to_effective_complexity`, `crude_bic_overcounts_flat_directions` | Proves multi-cycle Batch EIG telescopes exactly to effective model complexity $C_{\text{eff}}(D_{1:R})$, and explains why crude BIC falsely rejects superior degenerate models (`H5-MDL` vs `H2` on GRB2-SH3). |

---

## 2b. What Math Is *Actually* Hard? (Physical Finiteness: No Infinities in the Real World)

**Do we need to solve Kolmogorov complexity $K(x)$? No — and in the real physical world, uncomputability doesn't even arise.** Exact Kolmogorov uncomputability depends on allowing *infinite* tape and *unbounded* runtime ($t \to \infty$, i.e., the halting problem) or exact infinite-precision continuums. In real biology and physics, there are **no infinities**: every molecule, genome, and cell has finite length $L$, finite energy/atoms, finite precision $\epsilon$, and finite physical timescale $t_{\max}$. Inside any finite bounded box `(bits ≤ B, time ≤ t_max, precision ≥ ε)`, **optimal compression IS computable in principle**, and finite approximations can be made **arbitrarily accurate**.

What replaces uncomputable $K(x)$ in real science is **restricted MDL / Stochastic Complexity** over structured finite-precision physical classes (Rissanen 1978, 1996) and **time-bounded complexity** $Kt(x)$. Crucially, in the Gaussian/Laplace regime, **effective model complexity** and **Batch Expected Information Gain (EIG)** collapse into **one single computable log-determinant functional** (with Fisher-weighted Jacobian $G$ and prior precision $\lambda_0$):
$$C_{\text{eff}}(M;\, D_n) = \frac{1}{2}\log_2 \det\!\left(I + \frac{1}{\lambda_0\sigma^2} G_{\text{train}}^\top G_{\text{train}}\right), \qquad \text{EIG}(D_{\text{new}} \mid D_n) = C_{\text{eff}}(M;\, D_n \cup D_{\text{new}}) - C_{\text{eff}}(M;\, D_n)$$
Effective complexity is the **integral** (total bits already extracted from data into $M$), and Batch EIG is its **discrete derivative** (`eig_telescopes_to_effective_complexity`).

So what *is* genuinely hard in the finite physical world is **never uncomputability**—it is **finite-compute search complexity**, **finite-sample statistical geometry**, and **misspecified experimental design**:

1. **Statistical-to-Computational Gaps (SQ / Low-Degree Hardness vs. Physical Locality):** Even for a tiny, computable $k$-way interaction over $d$ features, statistical identification needs only $O(k \log d)$ samples, yet every Statistical Query / gradient / low-degree algorithm needs $\Omega(d^{k/2})$ compute in the worst case (Kearns 1998; Kunisky–Wein–Bandeira 2019). The real math challenge is proving **when biological structure (3D spatial contact graphs, hierarchical composition, physical smoothness)** collapses $d^{k/2}$ down to polynomial time.
2. **Singular Learning Theory (Watanabe's RLCT $\lambda$ for Degenerate Biophysical Models):** In multi-state Boltzmann models, mixtures, low-rank factorizations ($UV^\top$), and neural nets, the Fisher information matrix is **singular** (flat directions), causing crude BIC ($k/2 \ln n$) to fail (`crude_bic_overcounts_flat_directions`, observed directly on GRB2-SH3 `H2` vs `H5-MDL`). Watanabe (2009) proved exact free energy is governed by an algebraic-geometric invariant—the **Real Log Canonical Threshold $\lambda \le k/2$**—whose finite-sample computation/estimation for structured biophysical compositions is genuinely hard algebraic geometry + statistical physics.
3. **Trajectory-Dependent Adaptive-Holdout Bounds:** Standard union bounds are too loose for correlated structural edits; tight, non-vacuous generalization bounds tracking the mutual information $I(M_{\text{selected}};\, D_{\text{val}})$ across discrete+continuous `Expand → Contract` trajectories remain open (Dwork et al. 2015; Russo & Zou 2016).
4. **Misspecified Multi-Assay Causal Experimental Design:** Standard Batch EIG assumes the true law lies *inside* our current parametric class. Choosing wide parallel `(sequence, assay)` batches that are simultaneously optimal for estimating parameters inside known hypotheses *and* exposing unknown unmodeled mechanisms outside the portfolio has no closed-form theory yet.

---

## 3. Part II — Mission Statements for the Four Truly Hard Problems

Everything proved above clears the structural fog. What remains are **four genuinely hard, open research problems** that cannot be settled by simple algebra alone—each needs dedicated algorithmic breakthroughs and locked empirical benchmarks. (Per **F43: Capability-Horizon Triage** in `reasoning_helper` branch `feat/capability-horizon-triage`, these four missions intentionally invest today in locked terrain, nulls, and discriminating experiments rather than brittle solver crutches, so stronger future models can attack them directly.)

---

### HARD MISSION 1 — `proposer-frontier`: Compute-Bounded Structural Proposal Under Masking & Reachability Traps

- **Why it is genuinely hard:** `basa_optimal_compression` assumes `hComplete` (whenever a shorter model exists, the proposer finds an improving move), while `proposer_verifier_asymmetry` shows blind search requires $\Omega(M)$ trials. Across `self-abstracting-networks`, the hardest unresolved failure is **proposing the right hidden rare mechanism or multi-step rewrite inside a realistic compute budget** (seen in `MR001`/`MR004` rare-feature masking where CNNs miss ~90% of rare TFs, and in `RESEARCH_SUMMARY.md` where Hasse traversal struggled to beat random restarts).
- **Ultimate Objective:** Invent a **compute-bounded proposer** combining residual gradient/attribution geometry, direct sparse enrichment (`autoseed`), wormhole parallel interpolation, and discrete symbolic/LLM refactoring that beats **both** tuned end-to-end neural nets AND random-restart/fixed-factorization baselines at **matched total wall-clock compute** (including search time).
- **Locked Scoreboard & Falsifiers:**
  1. Synthetic masked long-tail benchmarks (`MR001`/`MR004` + `REACHABILITY_TRAP` + 2-bit/3-bit parity decoys): rare-feature recall (`M50_rare`), false-discovery rate, and total MDL bits at fixed wall-clock budget.
  2. Real biological benchmarks: Sahu 80-bp (`Gap 1` from `0.750` toward `E2E_ceil = 0.591`) and GP5d 170-bp at `N = 50k–200k`.
- **Smallest Next Discriminating Experiment:** Compare (a) `r_BB`-attribution + `autoseed` hybrid proposer, (b) wormhole parallel-bridge + masked pruning, and (c) matched-compute random restarts on `MR004` + Sahu 80-bp.
- **Kill / Pivot Criterion:** Discard any discrete graph-search heuristic that fails to beat matched-compute random restarts + L1/group-sparse pruning by $\ge 2\times$ in rare-feature recall or $\ge 5\%$ in held-out NLL.

---

### HARD MISSION 2 — `prequential-gate`: Tight Finite-Sample Prequential & Reusable-Holdout Gating

- **Why it is genuinely hard:** Our Lean 4 theorem `adaptive_guard_bounds_accepted_steps` proves a *fixed* bit surcharge stops drift, but choosing the surcharge too large blinds the learner to genuine rare/weak motifs (power loss), while choosing it too small lets 50+ autonomous rounds overfit a fixed validation split (adaptive holdout leakage; Dwork et al. 2015). Furthermore, Round 3 on GRB2-SH3 showed crude two-part Rissanen MDL over-penalized `H5-MDL` relative to `H2` at $N=5,279$, whereas held-out prequential NLL (`-0.440` vs `-0.303`) got the right answer.
- **Ultimate Objective:** Replace all ad-hoc validation cutoffs (`val_mse < cur - 1e-4`, `auc_gain > 0.005`) with a unified **prequential / online-coding + permutation-calibrated bit gate** that achieves **< 5% family-wise false-discovery rate across 50+ autonomous rounds** without sacrificing recall on weak biological signals.
- **Locked Scoreboard & Falsifiers:**
  1. **200-null dependence-preserving permutation stress test** (matching `connectome-extension` v0.1.7 rigor): zero spurious expansions accepted across 200 shuffled/dinucleotide-preserved null runs.
  2. **Power & calibration check:** Recover $\ge 90\%$ of planted weak/rare mechanisms on synthetic DNA + synthetic 56-aa DMS and preserve GRB2-SH3's `r = 0.9143` / `NLL = -0.440`.
- **Smallest Next Discriminating Experiment:** Benchmark (a) split-sample prequential NLL, (b) Gaussian/Laplace marginal likelihood (evidence), and (c) Thresholdout / nested-CV bit gates across 200 null runs + 20-round real Sahu/GRB2-SH3 trajectories.
- **Kill / Pivot Criterion:** Reject any gate whose null FWER exceeds `5%` OR whose rare-mechanism power drops $> 10\%$ below an oracle single-split test.

---

### HARD MISSION 3 — `amortized-library`: Soft Multi-Task Biophysical Library Transfer (Closing the Domainome & Cross-TF Walls)

- **Why it is genuinely hard:** Our Lean 4 theorems (`library_amortization_strict_gain`, `soft_prior_avoids_catastrophe`) prove *when* shared libraries help in principle, but **actually constructing a soft reusable biophysical library $\mathcal{L}$ across hundreds of divergent biological systems** without negative transfer is unsolved. Empirically, on **Domainome 1.0 `PF00046`** (6 unseen human homeodomains), both our additive biophysical model and escalated `r_BB_esc` hit a **`12.2%` cross-protein domain-shift wall** above the replicate noise floor; similarly, integrating `TFin3D` in-vitro affinities into cell-based expression (`self-abstracting-networks/MISSION.md`) remains an open prior-integration challenge.
- **Ultimate Objective:** Build a soft, revisable multi-task library learner $\min_{\mathcal{L},\{M_t\}} L(\mathcal{L}) + \sum_t [L(M_t \mid \mathcal{L}) + L(D_t \mid M_t)]$ that pools 3D structural packing energies, evolutionary MSA couplings, and in-vitro `TFin3D` priors across protein/TF families—strictly beating both per-domain models and end-to-end Transformers on unseen proteins/TFs while gracefully degrading to $\le 1$-bit overhead on mismatched families.
- **Locked Scoreboard & Falsifiers:**
  1. **Domainome 1.0 multi-family benchmark** (`PF00046` Homeobox, `PF00018` SH3, `PF00595` PDZ, `PF00397` WW): whole-domain unseen-protein holdouts calibrated against exact replicate `sigma^2` Bayes ceilings (target on `PF00046`: lift unseen-domain $r$ from `0.743` toward the `0.815` replicate ceiling!).
  2. **Negative-transfer stress test:** Inject an intentionally corrupted/mismatched structural prior and verify the soft escape hatch loses `< 0.005` in Pearson $r$ vs. blank slate.
  3. **DNA prior-integration check:** Integrate `TFin3D` `.pfmc2`/`.admc2` priors softly into GP5d / DREAM expression and beat both rigid-prior and prior-free baselines.
- **Smallest Next Discriminating Experiment:** Add 3D atomic packing / solvent-accessibility + MSA evolutionary log-odds as **soft hierarchical basis features** (`w_lib^T phi_3D_MSA + delta_family`) on Domainome `PF00046` + `PF00018` SH3 and test whole-domain transfer into GRB2-SH3.
- **Kill / Pivot Criterion:** Discard any shared library representation that fails to improve held-out NLL on unseen proteins by $\ge 0.03$ bits/variant or causes $> 0.01$ regression under corrupted-prior stress tests.

---

### HARD MISSION 4 — `causal-active-science`: Joint Sequence-and-Assay Multi-Cycle Batch EIG Under Cost $\alpha R + \beta B$

- **Why it is genuinely hard:** Both theory (`irreducible_interventions_observational_equivalence`) and real GRB2-SH3 data (`2VWF` chain-B check: `0.53×` ligand enrichment from bPCA alone) prove that **no single-assay observational dataset can separate gauge-degenerate physical mechanisms** ($\Delta G_{\text{fold}}$ vs. $\Delta G_{\text{bind}}$, or correlated enhancer TFs). Extending `reasoning_helper`'s cycle–budget tradeoff ($\alpha R + \beta B$) and our Round 3 Laplace Batch EIG from choosing *sequences in one assay* to **jointly choosing wide parallel batches of `(sequences, assay_type)` across $R$ cycles** (e.g., allocating budget across aPCA abundance, bPCA binding, CAP-SELEX, and STARR-seq) is a hard non-convex multi-assay experimental design problem.
- **Ultimate Objective:** Build a **joint multi-assay Batch EIG planner** that chooses *both* which sequences/mutants AND which orthogonal assay(s) to run in each wide cycle—breaking causal/physical gauge degeneracies in the minimum number of cycles $R$ and total assay cost $\alpha R + \beta B$.
- **Locked Scoreboard & Falsifiers:**
  1. **Real paired multi-assay DMS benchmark (Faure et al. GRB2-SH3 aPCA + bPCA & PSD95-PDZ3 aPCA + bPCA):** Starting from undersampled single-assay data, measure (a) unseen double-mutant NLL and (b) **zero-supervision 3D ligand-interface recovery** (`2VWF` chain B / `1BE9` peptide enrichment) after 1–2 wide cycles vs. random and single-assay-only baselines.
  2. **Coupled DNA synthetic/real multi-assay benchmark:** Jointly allocating budget between in-vitro TF binding (`HT-SELEX`/`CAP-SELEX`) and cellular expression (`STARR-seq`/`MPRA`) to separate intrinsic affinity from cooperative activation.
- **Smallest Next Discriminating Experiment:** Download Faure et al.'s paired **GRB2-SH3 abundance (aPCA) + binding (bPCA)** tables, run 2-cycle joint `(mutant, assay ∈ {aPCA, bPCA})` Batch EIG, and verify whether it simultaneously breaks the `2VWF` chain-B gauge degeneracy ($\ge 3\times$ interface enrichment) and matches full-library accuracy with $\ge 3\times$ fewer total measurements.
- **Kill / Pivot Criterion:** Discard any multi-assay EIG scheduler that fails to beat balanced random `(aPCA + bPCA)` sampling by $\ge 1.5\times$ in interface-recovery AUROC or held-out NLL at matched cycle count $R$ and total budget $B$.

---

## 2c. Irreducible ("Prime") Operator Basis, Reuse-vs-Mint Law & MIXED (`FQW-JTH + EKI`) Dominance

Quotienting syntactically distinct programs that return identical outputs on identical inputs (`quotient_wolfram_preserves_exact_optimum`) is the direct algebraic analogue of **prime factorization** (and Krohn–Rhodes decomposition / Ruelle–Ihara dynamical zeta products over primitive cycles): every composite model decomposes into a finite set of **irreducible ("prime") algorithmic operators**.

Four additional Lean 4 theorems in [`proofs/MetaLearningTheory.lean`](proofs/MetaLearningTheory.lean) (Part 9, bringing the total to **44 verified theorems**) formalize the exact operational law:

| Lean 4 Theorem | Mathematical Law | Operational Consequence |
|---|---|---|
| `reuse_known_prime_beats_reminting` | Whenever a target lies in the existing prime library (`idxBits < mintBits`), indexing it strictly lowers MDL vs. rediscovering from scratch. | **Use all known prime algorithms when you can** (`EKI:algo_library`: Semi-Markov DP, FFT, Grand-Canonical Order-1, Orthogonal Order-2, Low-Rank Contacts). |
| `irreducible_target_requires_new_prime_minting` | Whenever every *compact/bounded* composition in the current library closure leaves residual `err > 0`, only minting a new prime `pNew ∉ Closed` closes the residual without blowing up complexity. | **Mint useful new compressing operators when existing compact ones cannot explain the residual** (`FQW-JTH` + `Hierarchical L2 FQW`). |
| `compression_not_expressiveness_drives_minting` | A small universal basis (neural graph / finite gate set) ALREADY achieves `err = 0` on any finite domain; minting a new compressing operator `pComp` of length `L_p` is strictly about **amortized compression** (`L_p + T·cShort < T·cUniv`), NOT expressiveness — and if a finite library already compresses the actual physical domain, we do *not* need infinitely many primitives (F44!). | Never confuse a universal approximator's expressiveness with compression; mint new operators *only* when they strictly compress recurring structure across data/tasks, and stop once the finite domain is compressed! |
| `mixed_fqw_plus_eki_strictly_dominates_pure_strategies` | In any domain with a large known compressing algorithm (`L(aBig) > B_fqw`, in `EKI`) and a small novel compressing mechanism (`L(aNew) ≤ B_fqw`, not in `EKI`), `FQW-JTH` alone misses `aBig`, `EKI` alone misses `aNew`, and **`MIXED` solves BOTH**. | Formal proof that the **3-Scale `MIXED` Stack (`SIMPLE` + `FQW-JTH` + `Hierarchical L2 FQW` + `EKI:algo_library`)** strictly dominates either pure strategy. |

---

### HARD MISSION 5 — `prime-operator-synthesis` (F43 Cavalry-Deferred Frontier): Autonomous Invention of Deep / Large Prime Algorithms

- **Why it is genuinely hard (and F43-tagged for the Cavalry):** Our finite-box FQW-JTH (`quotient_wolfram_preserves_exact_optimum`, Schwartz–Zippel continuous probing, local Jacobian/Hessian triage) solves **depth-1–2 smooth algebraic skeletons** in milliseconds, while `EKI:algo_library` supplies known large algorithms (`L(p) ~ 50–300` lines: FFT, Semi-Markov DP, CTMC). What remains genuinely unsolved is:
  1. **Autonomous synthesis of truly large novel prime algorithms** ($L(p) \gg B_{\text{FQW}}$) directly from data without `EKI` — e.g., inventing a new dynamic-programming transfer matrix or spectral transform from raw residuals;
  2. **Worst-case exact equivalence quotienting** beyond smooth probe sets (`co-NP-complete` for arbitrary discrete Boolean circuits on $\{0,1\}^L$; undecidable on unbounded $\mathbb{N}$ by Rice's Theorem);
  3. **Optimal prime-basis evolution** across many domains (when to factor a messy depth-3 composite into a reusable new prime operator — formal Wake–Sleep anti-unification with finite-sample MDL guarantees).
- **F43 Capability-Horizon Triage (Wait for the Cavalry on Search, Invest in Terrain Today):** Do **not** build brittle heuristic program-synthesis crutches today for $L(p) \gg B_{\text{FQW}}$. Invest today in **model-invariant terrain** — locked multi-scale benchmarks (Fiber-seq multi-kb chromatin, GRB2-SH3, Domainome, synthetic periodic + semi-Markov + compositional ground truths), exact Schwartz–Zippel behavioral equivalence harnesses, and zero-leakage prequential MDL evaluators — so stronger future reasoning models ("the cavalry") can plug directly into `proposer_router.py` and replace `EKI:algo_library` with genuine autonomous prime-operator discovery.
- **Smallest Next Discriminating Experiment:** Benchmark whether a stronger future proposer can autonomously rediscover `SemiMarkov1DStatMech` (phased linker potential $V(\ell)$) or `SpectralFFTPeriodicModule` from raw sequence residuals *with `algo_eki` disabled*, evaluated strictly on locked prequential MDL + zero-peeking multi-scale critic sufficiency.
- **Kill / Pivot Criterion:** Reject any heavy discrete program-synthesis search that fails to beat `MIXED (FQW-JTH + Hierarchical L2 FQW + EKI:algo_library)` on locked held-out MDL at matched wall-clock compute.

---

## Verification Command (All 44 Lean 4 Theorems)

```bash
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/AdversarialSelfAbstractor.lean
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/GenerativeResiduals.lean
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/MetaLearningTheory.lean
```
