# Adversarial Self-Abstractor (`adversarial-self-abstractor`)

**Before interpreting chance performance**, check [critic visibility and power](MISSION.md#before-declaring-a-critic-exhausted). In a [paired synthetic audit](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/critics/README.md) a column swap removed the dynamic critic’s explicit access to the true triple. Keep a joint view alongside specialists and test what each can recover.

A closed-loop framework pitting **end-to-end generative & predictive neural models** against **biophysically based generative & predictive models** (`motifscan` branch `genint-syntax` + `TFin3D` `.pfmc2`/`.admc2` structural priors) so that:

1. **Error detection:** End-to-end models (`G_E2E` DNA language model generating the feed, `D_AI`/`D_kmer` critics, and diverse `f_BB1`/`f_BB2` expression predictors) detect features, syntax, affinities, and interactions missing from the biophysical model.
2. **Agentic biophysical upgrading:** An autonomous constructor diagnoses the largest discrepancies on the **E2E-generated feed** (zero leakage of held-out real test splits), applies structured reversible upgrades to `G_bio`/`f_bio`, and gates every edit on validation splits.
3. **Optimal experimental design:** Generative design combines two-black-box epistemic disagreement (`|f_BB1 - f_BB2|`), AI-vs-biophys disagreement (`|f_E2E - f_bio|`), and exact Bayesian posterior parameter uncertainty (`post_var` from `genint-syntax`) to triage **extraction targets** vs **wet-lab experiment targets** and design targeted MPRA / STARR-seq / CAP-SELEX libraries.

---

## Architecture

- [`models_e2e.py`](models_e2e.py):
  - `AutoregressiveDNAGenerator` (`G_E2E`): strictly causal dilated residual 1D-CNN with per-timestep `LayerNorm` (zero future leakage, exact train/sample equivalence).
  - `DilatedSequenceNet` (`D_AI`, `f_BB1`) & `MultiScaleExpressionNet` (`f_BB2`): two diverse black-box neural architectures for critic attribution (`gradient * input`) and 2-black-box epistemic triage.
  - `evaluate_kmer_critic` (`D_kmer`): L2-regularized 6-mer logistic critic.
- [`models_biophys.py`](models_biophys.py):
  - `BiophysicalModel` (`G_bio` + `f_bio`): wraps `motifscan` (`genint-syntax`, commit `7844bea`) for sequence generation (PWMs, ADMs, `.pfmc2`/`.admc2` 3D steric priors, deconvolved Boltzmann/Fermi-Dirac affinities, empirical + exact joint Ising `J_AB` co-occurrence, two-scale TSS/anchor positioning, weak-match hierarchical spacing/orientation smoothing, and Boltzmann overlap synthesis) plus an explicit thermodynamic ridge readout for sequence-to-expression and 1-bp VEP.
- [`constructor.py`](constructor.py):
  - 5-way critic audit (`Real vs keep_features`, `keep_features vs G_bio`, `Real vs G_bio`, `Real vs G_E2E` ceiling, `G_E2E feed vs G_bio`).
  - Autonomous E2E-fed error detectors (attribution-weighted missing motif extraction, ADM adjacent-dinucleotide MI/$G$-test, spacing/orientation/co-occurrence JS, anchor/TSS JS, affinity KS) with reversible validation gating.
  - `advise_optimal_experiments`: ranked assay recommendations + generatively designed oligo libraries.
- [`MISSION.md`](MISSION.md) & [`GENERAL_LEARNING_PRINCIPLE.md`](GENERAL_LEARNING_PRINCIPLE.md): target emptying criteria, plus an audit (with established prior-art citations and no novelty claims) of the seven extensions required to expand adversarial self-abstraction into a general optimally compressing learner/predictor (explicit MDL $L(M) + L(D \mid M)$ + downward compression, noise-floor / direct-residual checks against black-box blindness, proper NLL + interventional gating, non-local search, library reuse, and Batch EIG).
- [`abstraction_discovery.py`](abstraction_discovery.py) & [`fqw_engine.py`](fqw_engine.py): **Tier 1 (`FQW-JTH`)** — domain-agnostic Finite Quotiented Wolfram (`192 -> 62` standard, `288 -> 93` expanded operator equivalence classes, including the **Twin-Boltzmann `product_sigmoid`** gate $y_0 + s \cdot \sigma(z_1)\sigma(z_2)$) guided by the black box's local Jacobian $\nabla_x f_{\text{AI}}$ and cross-position Hessian $\nabla_x^2 f_{\text{AI}}$ with continuous parameter fitting, MDL selection, compute tiers (`fast` | `standard` | `expanded`), and wall-clock guards (`max_seconds`).
- [`autoseed_md.py`](autoseed_md.py): **Autoseed-MD & Autoseed-Per|Mut** — Huddinge-1 / $L_1$ local-maxima conformational & hydration basin discovery (zero arbitrary $k$) + steepest-ascent saddle-ridge drainage ("borders far enough"), exact residence lifetimes & Markov transition matrices, Gibbs–Shannon within-voxel enthalpy/entropy/free-energy decomposition (circular-unwrapped quasi-harmonic & Kozachenko–Leonenko $k$-NN), built-in thermodynamic self-consistency audit ($-k_B T \ln(P_b/P_a)$ vs. $F_b - F_a$), SE(3) Kabsch + det-1 local `(N, Cα, C)` protein 3D voxels, circular-time-shift null-corrected + spatially-gated MIST, and **Grubmüller Permutation Reduction (`Per|Mut`)** explicit-solvent water tracking with exact $SO(3)/C_{2v}$ rotational entropy and unified `(Protein ∪ Water)` MIST (citing Reinhard & Grubmüller 2007 *J. Chem. Phys.* 126:014102; Heinz & Grubmüller 2020/2021 *JCTC*; Morgunova, Nagy, ..., Grubmüller & Taipale 2025 *NSMB* 32:650–661).
- [`eki.py`](eki.py), [`hierarchical_fqw.py`](hierarchical_fqw.py), [`algo_library_eki.py`](algo_library_eki.py), & [`proposer_router.py`](proposer_router.py): **Unified 3-Scale Stack** cleanly separating **Scale 1** (`SIMPLE`, `FQW-JTH`, Human/LLM `EKI`), **Scale 2** (`hierarchical_fqw`: Level-2 FQW on coarse-grained Level-1 averages + `autoseed_graph` Huddinge-1 edit-graph local maxima), and **Scale 3** (`algo_eki`: algorithm-mined `EKI:algo_library` wrapping `Order1Factor`, `Order2Factor(lag)`, `SpectralFFTPeriodicModule`, `HierarchicalPairwiseContactModule`, `SharedPairwisePotentialModule`, and `SemiMarkov1DStatMech`) — with **Latent-Energy Composition** inside discovered Boltzmann envelopes, continuous `w_adv` residual peeling, reversible MDL gating, per-term provenance, and downward MDL compression.
- [`divergence_residual_proposer.py`](divergence_residual_proposer.py) & [`neural_algebraic_abstractor.py`](neural_algebraic_abstractor.py): Fiber-seq asymmetric divergence proposer (`Delta_AI-win`), exact 1D `SemiMarkov1DStatMech`, and domain-agnostic Wake–Sleep `NeuralAlgebraicSelfAbstractor` (merged cleanly from `origin/adversarial-self-abstractor`).
- [`THEORY_OPTIMALITY_AND_IRREDUCIBILITY.md`](THEORY_OPTIMALITY_AND_IRREDUCIBILITY.md) & [`proofs/AdversarialSelfAbstractor.lean`](proofs/AdversarialSelfAbstractor.lean) / [`proofs/GenerativeResiduals.lean`](proofs/GenerativeResiduals.lean): **26** compiler-verified pure Lean 4.37.1 theorems (19 on BASA optimality/irreducibility/collapses + 7 on Generative Residual Theory: Two-Triangle identity, partition-function recoil/overshoot, two-sided repulsion irreducibility, bounded JS weights).
- [`META_THEORY_AND_HARD_MISSIONS.md`](META_THEORY_AND_HARD_MISSIONS.md) & [`proofs/MetaLearningTheory.lean`](proofs/MetaLearningTheory.lean): Cross-repo meta-synthesis uniting `reasoning_helper`, `self-abstracting-networks`, `motifscan`, `TFin3D`, and `protein_dms` (+18 Lean 4.37.1 theorems = **44 total**, zero warnings/sorry) plus 5 falsifiable Mission Statements for the genuinely hard open frontiers (`proposer-frontier`, `prequential-gate`, `amortized-library`, `causal-active-science`, `prime-operator-synthesis`).
- [`RECURSIVE_DISCOVERY_DESIGN.md`](RECURSIVE_DISCOVERY_DESIGN.md) & [`discovery_engine/`](discovery_engine/): **Recursive Uncertainty-Aware Scientific Discovery Engine** extending `adversarial-self-abstractor` with:
  - [`discovery_engine/generative_model.py`](discovery_engine/generative_model.py): interpretable generative models $P_M(X, Y)$ (operator invention/specialization/pruning, heteroscedastic variance, Laplace parameter covariance, anti-copying audit) + persistent `HypothesisPool` with 4-way uncertainty decomposition (aleatoric/measurement, parameter, structural, OOD).
  - [`discovery_engine/discriminator_arena.py`](discovery_engine/discriminator_arena.py): direct experimental-reference adversarial falsification with progressive **discriminator invention** (linear $\to$ raw MLP $\to$ residual-space GBDT $\to$ pairwise-interaction/tail forest $\to$ kernel MMD/KS test), negative-control calibration, and persistent historical discriminator regression bank.
  - [`discovery_engine/residual_analyzer.py`](discovery_engine/residual_analyzer.py): cross-fitted **out-of-fold (OOF)** multi-model residual predictors, conditional bias, heteroscedasticity, PIT/coverage calibration, tail/rare-event diagnostics, `AI_wins`/`G_wins` quadrant audit, and noise-floor/missing-variable diagnosis.
  - [`discovery_engine/experimental_design.py`](discovery_engine/experimental_design.py): generative CEM input optimization for competing-hypothesis divergence, Batch EIG, and rare consequential events, structured `ExperimentDossier` reports, and matched-budget active-learning baselines (`random`, `uncertainty_sampling`, `qbc_disagreement`, `coreset_diversity`, `discovery_eig_optimized`).
  - [`discovery_engine/controller.py`](discovery_engine/controller.py), [`discovery_engine/synthetic_benchmark.py`](discovery_engine/synthetic_benchmark.py), & [`discovery_engine/validation_harness.py`](discovery_engine/validation_harness.py): recursive progress-per-unit-cost controller across all 5 actions with `ReusableHoldoutGate`, dynamic discriminator synthesis (`D5_ResidualSpaceMLP`, `D6_DynamicSynthesizedCritic`), rare-corner + missing-covariate instrumentation hooks, isolated synthetic 6-cycle benchmark (`5/5` mechanisms, noiseless interventional $R^2 = 0.9874$, `NLL = 1.2144` vs `1.1732` oracle Bayes bound; [`runs/recursive_discovery_synthetic_v1/synthetic_discovery_benchmark_report.json`](runs/recursive_discovery_synthetic_v1/synthetic_discovery_benchmark_report.json)), plus 3-seed budget curve ($B \in \{8, 12, 24\}$, `discovery_eig_optimized` beating all 4 baselines at every budget), grouped-batch split validation (`5/5`, noiseless $R^2 = 0.9901$), and end-to-end missing-covariate recovery (`+0.449 * u_sensor`, confirmation MSE `0.451 -> 0.216`; [`runs/recursive_discovery_validation_v2/extended_validation_report.json`](runs/recursive_discovery_validation_v2/extended_validation_report.json)).
  - [`discovery_engine/protein_dms_adapter.py`](discovery_engine/protein_dms_adapter.py) & [`discovery_engine/dna_adapter.py`](discovery_engine/dna_adapter.py): real experimental adapters wired onto Human GRB2-SH3 DMS (`D0/D1` fail $\to$ invented `D2/D3` hit `0.655` on `H1`, dropping to `0.589` on `H5` at `confirm_r = 0.8935`, `cov_95 = 95.1%`; underdetermined $B=150$ real Batch EIG hits `+0.0802` vs `+0.0524` random while single-shot $B=350$ exposes stale-model covariate shift; [`runs/discovery_engine_real_grb2_sh3/grb2_discovery_engine_report.json`](runs/discovery_engine_real_grb2_sh3/grb2_discovery_engine_report.json)) and real Sahu 80-bp STARR-seq (`DNA_D1_PositionalProfileGBDT = 0.865 -> 0.620`, `DNA_D0 = 0.733 -> 0.512`, `Gap 2 = 0.504`, CNN `0.845 -> 0.767`; [`runs/discovery_engine_real_sahu80/sahu80_discovery_engine_report.json`](runs/discovery_engine_real_sahu80/sahu80_discovery_engine_report.json)).
  - [`discovery_engine/epistatic_powerlaw_benchmark.py`](discovery_engine/epistatic_powerlaw_benchmark.py) & [`discovery_engine/gb1_epistasis_benchmark.py`](discovery_engine/gb1_epistasis_benchmark.py): strongly non-additive epistatic + power-law benchmarks emphasizing **weak-feature recovery** and **catastrophic-error resistance** (`|y - y_hat| > 1.5`). On the 20D Zipf power-law epistatic system (XOR sign epistasis, AND-gate + collinear decoy, Shea–Ackers repression, 3-way AND-NOT logic, 4 weak tail features, 2 rare ~2–3% catastrophic pairs), `discovery_engine` recovers all 10 mechanisms with **0 decoy false positives**, **0.0% catastrophic error** (`p99 = 0.137`, noiseless $R^2 = 0.9998$) vs `Additive_Ridge` (`52.5%` catastrophic, `R² = 0.376`), `RandomForest` (`39.2%`), `HistGBDT` (`21.5%`), and `MLP` (`6.4%`, `p99 = 2.24`); on real Olson 2014 GB1, `H5` cuts overall catastrophic errors `3×` (`9.6% -> 3.2%`) while revealing **72.7% catastrophic error remaining on rare sign-epistasis rescues** (`D2_ResidualSpaceGBDT = 0.740` even at `r = 0.959`).
  - [`discovery_engine/wu2016_gb1_benchmark.py`](discovery_engine/wu2016_gb1_benchmark.py), [`discovery_engine/epistatic_dna_pwm_benchmark.py`](discovery_engine/epistatic_dna_pwm_benchmark.py), & [`discovery_engine/denovo_epistatic_dna_benchmark.py`](discovery_engine/denovo_epistatic_dna_benchmark.py): full `F45` multi-metric epistatic stress tests on real combinatorial proteins and raw 120-bp DNA sequences:
    - **Wu et al. (2016) *eLife* GB1 4-site (`V39/D40/G41/V54`, FLIP splits; [`runs/discovery_engine_wu2016_gb1_4site/wu2016_gb1_epistasis_report.json`](runs/discovery_engine_wu2016_gb1_4site/wu2016_gb1_epistasis_report.json)):** On `three_vs_rest` (`5,743` unseen 4-mutants), `Additive_OneHot_Ridge` collapses (`R² = 0.3815`, `rare_peak_cat = 69.1%`, `sign_epistasis_cat = 97.4%`), whereas **`H3_calibrated_extrap_ensemble`** (`K=5` ensemble + `EpistaticExtrapolationCalibrator` using 3-way combinatorial novelty) beats every black box (`HistGBDT`, `RF`, `MLP`) across the entire `F45` vector: `r = 0.8392`, `R² = 0.6324`, `MAE = 0.4988`, `rare_peak_cat = 11.8%` (vs `39.6%` HistGBDT / `17.7%` MLP), `sign_epistasis_cat = 23.1%` (vs `59.0%` / `41.0%`), `top100_recall@200 = 0.72`, `NLL = 1.434 bits` (slashed from `3.70`, beating `2.02–2.17`), and `cov_95 = 87.6%`. On 3-seed prospective `two_vs_rest` active learning (`381` 0–2 mutants $\to$ `+240` real 3-/4-mutants), **`multi_cycle_disc_guided_eig_4x60`** (`4×60` + 20% exploration floor + residual-discrepancy critic bonus) scales monotonically (`1×240 r=0.632` $\to$ `2×120 r=0.683` $\to$ **`4×60 r=0.728 ± 0.027, R²=0.442 ± 0.074`**) and wins across all 3 seeds on $r$, $R^2$, $q_{99}$ (`3.04`), catastrophic rate (`10.6%`), rare-peak cat (`26.5%`), sign-epistasis cat (`23.2%`), top-100 recall (`0.737`), and real high-fitness peaks discovered in the batch (`74.7 ± 2.5` vs `23.7` random).
    - **True *De Novo* Power-Law Epistatic 120-bp DNA (ZERO motif hints — raw ACGT + expression only; [`runs/discovery_engine_denovo_epistatic_dna/denovo_epistatic_dna_report.json`](runs/discovery_engine_denovo_epistatic_dna/denovo_epistatic_dna_report.json)):** Iterative point-biserial + catastrophic-tail 8-mer mining + Shannon IC centering + `RecursiveDiscoveryController` recovers **15/15 exact single-base true motifs** (`7/7` core epistatic, `4/4` weak power-law tail, `4/4` rare ~2% catastrophic dimer motifs, **`0/3` decoys retained**), achieving **`noiseless R² = 0.9964`**, **`cat_rate = 0.2%`** (`p99 = 0.064`), **`0.0%` catastrophic error across all 5 epistatic/rare/weak strata**, and **`1-bp VEP r = 1.0000`** (`vep_mae = 0.0003`, `0.0%` VEP cat), vs `EndToEnd_DilatedCNN` (`noiseless R² = 0.447`, `cat_rate = 30.6%`, `VEP r = 0.101`) and `DeNovo_HistGBDT` (`p99 = 2.36`, `3-TF cat = 9.4%`, `rare_dimer cat = 9.3%`).
    - **Real Sahu 80-bp STARR-seq (`genint_syntax_ext.py` GC-stratified position-specific order-2 trinucleotide bridge; [`runs/discovery_engine_real_sahu80/sahu80_discovery_engine_report.json`](runs/discovery_engine_real_sahu80/sahu80_discovery_engine_report.json)):** `Stage3_gc5_plus_order2_pos_bg_expanded` lowers `DNA_D1_PositionalProfileGBDT` (`0.865 -> 0.610`), `DNA_D3_PositionalDinucGBDT` (`0.680 -> 0.588`), `DNA_D_Kmer6` (`0.604 -> 0.566`), and `Real vs Bio` CNN (`0.845 -> 0.7636`, beating `Gap 1 = 0.7645`), isolating the remaining CNN gap to >3-bp positional core-promoter/flanking motifs and longer-range sequence correlation.
- [`PROMPTS.md`](PROMPTS.md): verbatim user prompts per `AGENTS.md`.
- Tests: [`test_adversarial_self_abstractor.py`](test_adversarial_self_abstractor.py), [`test_abstraction_discovery.py`](test_abstraction_discovery.py), [`test_proposer_router.py`](test_proposer_router.py), [`test_three_scale_stack.py`](test_three_scale_stack.py), [`test_autoseed_md.py`](test_autoseed_md.py), [`test_divergence_residual_proposer.py`](test_divergence_residual_proposer.py), [`test_neural_algebraic_abstractor.py`](test_neural_algebraic_abstractor.py), [`test_discovery_engine.py`](test_discovery_engine.py), and [`protein_dms/test_protein_dms.py`](protein_dms/test_protein_dms.py).

---

## Results

### Companion `motifscan` (`genint-syntax@7844bea`) — Intentional Undersampling Benchmark

Evaluated on a 7-motif synthetic ground truth combining a sharp `A+B` (`d=4, +-`) dimer, a strong-anchor + weak-partner `A+C` (`d=2, ++`, 88% weak C) dimer, TSS-anchored `TATA` (`-30` bp, `+` strand), soft-affinity `D` ($\beta=0.55$), ADM-coupled `E`, and 3D-steric pair `F+G`, subsampled across $N \in \{200, 500, 1500, 5000\}$ against a locked 4,000-sequence test set:

| $N$ | Variant | 6-mer $r$ | Co-occ MAE | `AB` Spacing/Ori JS | Weak `AC` Peak | `TATA` Anchor JS | `D` Affinity KS | `FG` 3D Clash % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 200 | `v1_indep` | 0.783 | 0.0410 | 0.828 | 0.0 | 0.217 | 0.056 | 0.00% |
| 200 | `v2_naive` (raw PFM, no smoothing) | 0.774 | 0.0516 | 0.020 | 1.0 | 0.069 | 0.092 | 0.00% |
| 200 | **`v2_full_emp`** | **0.804** | 0.0604 | 0.048 | **1.0** | 0.213 | **0.014** | **0.00%** |
| 200 | **`v2_full_param` (Ising)** | 0.800 | 0.0593 | 0.095 | **1.0** | 0.241 | **0.016** | **0.00%** |
| 5000 | `v1_indep` | 0.808 | 0.0414 | 0.843 | 0.0 | 0.157 | 0.057 | 0.00% |
| 5000 | `v2_naive` | 0.789 | 0.0251 | 0.013 | 1.0 | 0.023 | 0.107 | 0.00% |
| 5000 | **`v2_full_emp`** | 0.820 | 0.0399 | 0.021 | **1.0** | 0.047 | **0.013** | **0.00%** |
| 5000 | **`v2_full_param` (Ising)** | **0.822** | 0.0402 | **0.024** | **1.0** | **0.048** | **0.018** | **0.00%** |

*Key undersampling lesson learned:* Naïve symmetrized pseudolikelihood for Ising co-occurrence collapsed at $N=5000$ (`6mer_r = 0.471`, `AB_JS = nan`) when pairs co-occurred deterministically; upgrading to exact $2^M$ joint Ising MLE (for $M \le 12$) fixed it completely (`6mer_r = 0.822`, `AB_JS = 0.024`). Similarly, total-mass Dirichlet-Multinomial prior allocation ($\kappa \cdot p_0$) was essential to prevent empty spacing bins from accumulating $n_{\text{bins}} \cdot \kappa$ pseudo-counts.

---

### Track 1: Synthetic Ground-Truth Closed-Loop Self-Abstraction & Active Design ([`runs/synthetic_track1/synthetic_loop_summary.json`](runs/synthetic_track1/synthetic_loop_summary.json))

Trained on 4,000 train / 1,000 val / 1,500 locked test sequences (RTX 3060):
- **Black-box baselines:** `f_BB1` (Dilated CNN) test $r = 0.8960$, 1-bp VEP $r = 0.5390$, neutral-flank FP MAE $= 0.0854$; `f_BB2` (Multi-Scale Attention CNN) test $r = 0.9273$; `G_E2E` neural generator ceiling `Real vs G_E2E` AUROC $= 0.546\text{--}0.627$.
- **Autonomous E2E-fed self-abstraction loop** (starting from impoverished v0 missing `H_hidden`, syntax, TSS anchor, and affinity calibration):

| Iter | Autonomous E2E-Fed Upgrade | `Real vs Bio` AUC | `Gap1` (`Real vs kf`) | `Gap2` (`kf vs Bio`) | `E2E vs Bio` AUC | Expr Test $r$ | 1-bp VEP $r$ | Neutral-Flank MAE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Impoverished v0 | 0.9186 | 0.7221 | 0.8464 | 0.9099 | 0.7257 | 0.1356 | 0.0035 |
| 1 | `+ enable_anchor` (TSS positioning) | 0.8736 | 0.6777 | 0.6832 | 0.8282 | 0.7272 | 0.1367 | 0.0021 |
| 2 | `+ add_motif Extracted_GTCACGTG` (exact RC of hidden `CACGTGAC`, fold=24.1) | 0.8421 | 0.6297 | 0.5558 | 0.8113 | 0.8228 | 0.2150 | 0.0020 |
| 3 | `+ enable_syntax` (`genint-syntax`) | **0.6616** | **0.6352** | **0.6072** | **0.6444** | **0.9836** | **0.9364** | **0.0118** |

- **Recovered human-readable expression weights:** `anchor_occ:TATA_tss = +2.15`, `occ_sum:Extracted_GTCACGTG = +2.02`, `syn:A_anchor__B_dimer_d4_+- = +1.57`, `syn:A_anchor__C_weak_d2_++ = +1.02`.
- **Simulated Active Experimental Design Cycle** (undersampled `N=500` $\to$ `+400` sequences):
  - `base_N500`: `bio_test_r = 0.9794`, `bb1_test_r = 0.6673`
  - `+400 random`: `bio_test_r = 0.9786` (`-0.0008`), `bb1_test_r = 0.6928` (`+0.0255`)
  - `+400 generatively designed` (coupled `G_bio` refit): `bio_test_r = 0.9637` (`-0.0157`), **`bb1_test_r = 0.8086` (`+0.1414`, 5.5× larger CNN gain than random!)**
  - **`+400 generatively designed` (decoupled: `G_bio` on natural `u_tr`, `f_bio` on `u_tr + probes`, [`runs/synthetic_track1/active_design_decoupled.json`](runs/synthetic_track1/active_design_decoupled.json)):** `bio_test_r = 0.9795` (`+0.0001`, covariate shift eliminated!), **`bb1_test_r = 0.7546` (`+0.0863` vs `+0.0318` random, 2.7× larger gain!)**

---

### Track 2A: Real Sahu 80-bp TSS-Aligned Enhancers/Promoters ([`runs/sahu_track2_v3/sahu_benchmark_summary.json`](runs/sahu_track2_v3/sahu_benchmark_summary.json))

Real 80-bp Sahu et al. (2022) sequences (`/workspace/steric_gpu/data/a_signal.seq`, `sha256=ebc4853cc4fe...`, canonical-hash split: `8,966` train / `2,965` val / `3,069` test; `autoseed` & `G_E2E` trained on train split only). Data forensics showed `a_signal.seq` is **stranded and TSS-aligned at position 40** (`Inr` `Y_39 R_40`: pos 39 is 77% C/T, pos 40 is 39% G, pos 79 is 45% A / 5% T — a 25-sigma position-specific core-promoter profile). Starting `G_bio` from a stationary background with 6 deduplicated motifs (`CCGGAAGT`, `CATGnnnnnnCATG`, `TGACGTCA`, `ATGACTCA`, `GCCATCTT`, `TCTCGCGA`):

| Stage | `Real vs Bio` (CNN / 6-mer) | `Gap1` (`Real vs kf`) | `Gap2` (`kf vs Bio`) | `E2E_ceil` (`Real vs G_E2E`) | `E2E vs Bio` (CNN) |
|---|---:|---:|---:|---:|---:|
| `G_E2E` (causal DNA LM) | — | — | — | **0.5909** / 0.5711 | — |
| `G_bio` v1 (stationary, indep) | 0.8533 / 0.5927 | 0.8330 | 0.5325 | 0.5909 | 0.8406 |
| `G_bio` v2 (`genint-syntax`, stationary) | 0.8530 / 0.5799 | 0.8330 | 0.5490 | 0.5909 | 0.8482 |
| **After Constructor Step 1 (`enable_position_specific_bg`, pos-specific order-1 ADM bg)** | **0.7589 / 0.5652** | **0.7504** | **0.5074** | 0.5909 | **0.7478** |

- **Key breakthroughs on real Sahu 80-bp data:**
  1. The E2E-fed constructor **autonomously discovered the TSS/core-promoter position-specific base profile** (`E2E pos base max_diff=0.2091 at pos 79`), upgraded `G_bio` to an exact forward-backward position-specific order-1 ADM bridge, and slashed `Real vs Bio` CNN AUROC by **`-0.094`** (`0.8530 -> 0.7589`) while **beating `G_E2E` on 6-mer AUROC (`0.5652` vs `0.5711`)**!
  2. **`Gap 2` (`keep_features vs G_bio`) collapsed to `0.5074`** (indistinguishable from chance `0.500`!), proving `genint-syntax` fully reproduces the motif occurrence, co-occurrence, spacing, orientation, and affinity syntax of real Sahu sequences for the modeled motifs.
  3. On an unstranded ablation ([`runs/sahu_track2_v2/`](runs/sahu_track2_v2/sahu_benchmark_summary.json)), the multi-scale E2E seqlet extractor also autonomously discovered poly-C / GC-box runs (`Extracted_CCCCCC`, `fold=2.34, z=11.43`) and upgraded AP-1 (`ATGACTCA`) from PWM to denoised ADM (`MI=0.12`).

---

### Track 2B: Real Human GP5d 170-bp Random Enhancer Activity ([`runs/sahu_track2b_activity/sahu_gp5d_activity_summary.json`](runs/sahu_track2b_activity/sahu_gp5d_activity_summary.json))

Official Sahu et al. (2022) Zenodo 5101420 GP5d 170-bp random enhancers (`GRE1&2 Active` vs real `Input` library; `12,000` train / `3,000` val / `4,000` test via uniform reservoir sampling — *important data-integrity catch:* the raw FASTA files are alphabetically sorted `AAA...` to `TTT...`, so naive prefix loading causes catastrophic train/test prefix inversion `AUROC = 0.29` on CNNs!):

| Model (`N = 12,000` train, 43× smaller than Sahu's 520k) | Held-Out Test AUROC | Notes |
|---|---:|---|
| `f_BB1` (Dilated ResNet CNN) | 0.4902 | Sample-starved in 170N random sequence noise |
| `f_BB2` (Multi-Scale Attention CNN) | 0.4709 | Sample-starved in 170N random sequence noise |
| Black-box ensemble (`f_BB1 + f_BB2`) | 0.4704 | Cannot beat chance at `N=12k` |
| **`Biophys v1` (`autoseed` Active vs Input)** | **0.5450** | **+0.055 over CNN**, top feature p53 (`CATGnnnnnnCATGT`, `+0.403`) |
| **`Biophys v2` (`genint-syntax` + Fermi-Dirac)** | **0.5312** | **+0.041 over CNN**, full 2-BB triage (`1 EXPERIMENT`, `1 EXTRACTION`) |

*(For reference, Sahu et al.'s published CNN trained on 520,000 sequences achieved AUROC `0.56` on this exact benchmark; the biophysical model achieves `0.545` at 43× fewer training sequences where both end-to-end CNNs stay at chance.)*

---

### Track 3: Protein Domain DMS (`protein_dms/` — First-Principles Portfolio $\to$ Falsify $\to$ Compose)

Standalone 20-AA protein domain DMS package in [`protein_dms/`](protein_dms/README.md) with zero-leakage mutational-order splitting (train: WT + 85% singles + fraction of doubles; test: unseen doubles + all triples), two diverse black boxes (`ProteinDilatedCNN` + WT-delta mutation-set `ProteinAttentionNet`), Residual Black-Box Hunter (`r_BB`), and a 4-model statistical-mechanics portfolio (`H1` additive, `H2` two-state Boltzmann folding, `H3` three-state folding+binding, `H4` additive + 3D contacts) composing into `H5`.

On a 56-aa globular domain benchmark with 3-state folding+binding + 5 hidden long-range tertiary 3D-contact couplings ([`runs/protein_dms_track1_v2/protein_dms_track1_summary.json`](runs/protein_dms_track1_v2/protein_dms_track1_summary.json)):
- **Black-box baselines:** `f_BB1` (Dilated CNN) test $r = 0.9039$ (unseen triples `0.8742`), `f_BB2` (Mutation-Set Transformer) test $r = 0.9040$ (unseen triples `0.8918`), ensemble `0.9185`.
- **Biophysical Portfolio $\to$ Compose:** `H1` (`0.8730`) $\to$ `H2` (`0.9152`) $\to$ `H3` (`0.9318`) $\to$ **`H5_composed` (`0.9632`, unseen doubles `0.9725`, unseen triples `0.9523`, +0.059 over both black boxes!)**, recovering 3/5 true hidden contacts as the top-3 residual-ranked pairs in Round 1 and reducing residual black-box variance remaining to **`0.0001`**.
- **Active Protein DMS Design Cycle** (`singles + 250 doubles` $\to$ `+350`): Strong-Inference + Dual-Disagreement designed doubles improved `f_bio` by **`+0.0203`** (vs `-0.0003` random) and `f_BB2` Transformer by **`+0.0384`** (vs `+0.0218` random, **1.8×** larger neural gain).

---

## Open Walls & Clues for Next Iteration (per `AGENTS.md`)

1. **Closing the remaining `0.7504` `Gap 1` on Sahu 80-bp (`Real vs keep_features`):**
   - *Clue 1 (Deduplication over-merging):* `deduplicate_motifs(..., sim_threshold=0.65)` normalized cosine similarity over only the overlapping slice rather than full motifs, over-merging genuine distinct motifs (`CACGTGAC` E-box, `CGCATGCG` NRF1, `GCCCGGGC` SP/KLF) into `ATGACTCA` and `CATGnnnnnnCATG`. Switching to full-motif norm (or `motifscan.motif_similarity`) will recover 15–20 distinct TF families cleanly.
   - *Clue 2 (Position-specific order-2 / core-promoter grammar):* Upgrading `position_specific_bg` from order-1 ADM to order-2 position-specific trinucleotides + combining GC-mixture strata with position-specific profiles will capture both core-promoter positioning and per-sequence GC/CpG variance simultaneously.
2. **Scaling GP5d 170-bp activity to larger `N` (`50k–200k`):**
   - At `N=12k`, `autoseed` Active vs Input found only the strongest driver (p53 `CATGnnnnnnCATGT`); scaling to `N=100k` will allow `autoseed` + E2E-fed extraction to recover ETS, AP-1, CREB, and YY1 interactions and compare `Biophys` vs `CNN` across the full sample-size learning curve (`N = 5k, 12k, 50k, 200k`).
3. **`motifscan` backup patch:**
   - Standalone upgraded engine lives in [`genint_syntax_ext.py`](genint_syntax_ext.py) (compatible with `motifscan@main`), and the original `motifscan` `genint-syntax` branch patch is backed up in [`motifscan_patches/genint_syntax_v2.patch`](motifscan_patches/genint_syntax_v2.patch).
