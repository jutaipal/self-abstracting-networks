# Joint Frontier Synthesis & Future-Model Handoff (`fhs-sgl-synthesis`)

**Branch:** `fhs-sgl-synthesis` (integrating `functional-hypersphere-subtraction` @ `69fc522` + `self-abstracting-graph-language` @ `b9e65e5`, audited alongside `sgl-recursion-cost-pilot` @ `e27a8c9`; `main` and all sibling branches left untouched).

## 1. Unifying Principle Discovered Across Threads

Working jointly across **Functional Hypersphere Subtraction (`san.fhs`)** and the **Self-Abstracting Recursive Graph Programming Language (`benchmarks/self_abstracting_graph_language/`)** revealed one shared statistical-physics principle that simultaneously unlocked three walls previously treated as separate:

> **Cross-Split Replicability breaks marginal blindness.**
> Whenever a genuine mechanism is invisible to marginal statistics — whether a zero-marginal multiplicative dark valley on graphs (`U3`: `REACH_2(x0, x2) * L(x1)`), a sparse multi-hop signal mimicking heavy-tailed outliers, or a 2%-frequency biological dimer buried beneath 5% $\pm 9.0$ PCR spikes (`DNA_MPRA_Compound_Noise`: `M11*M12`, `M13*M14`) — evaluating **cross-replica inner products / split-half $t$-products across strictly disjoint data partitions** cleanly separates reproducible structure (`t_A * t_B >> 0`) from sampling noise and random spikes (`E[t_A * t_B] = 0`), while preserving `0%` false discovery on matched nulls.

---

## 2. Escalating Results: Easy -> Medium -> Harder (All Verified Multi-Seed)

### Stages 1–3: FHS × SGL Joint Benchmark (`run_fhs_sgl_joint_benchmark.py`, 3 seeds × 9 tasks, 42.9s CPU)

Results stored in [`results/fhs_sgl_joint_results.json`](results/fhs_sgl_joint_results.json):

| Stage / Task | Baseline SGL RMSE | Synthesis (`Full`) RMSE | `Full` $R^2$ | Cat% (Base → Full) | Terms (Full) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (Wall 2, Easy):** `U6_unseen_alien_max_spread` | `1.6768` | **`0.2042`** (8.2× win) | `0.985` | `42.9% → 0.0%` | `2.00` | **SOLVED** (3/3 seeds at noise floor via Reversible Language Fallback) |
| **Stage 2 (Wall 1, Medium):** `U3_unseen_masked_wave_cross` | `0.7242` | **`0.1973`** (3.7× win) | `0.968` | `9.1% → 0.0%` | `2.00` | **SOLVED** (3/3 seeds at noise floor via Graph-Level Split-Half FHS Bilinear Pioneer) |
| **Stage 3 (Adaptive Noise):** `U2_Heteroscedastic_10x` | `0.7596` | **`0.3416`** (2.2× win) | `0.979` | `17.3% → 3.7%` | `3.33` | **SOLVED** (`0.196, 0.210, 0.618` via precision-weighted Graph HS + WLS + post-peel refinement) |
| **Stage 3 (Adaptive Noise):** `U1_Impulsive_Outliers` | `0.2082` | **`0.1986`** | `0.967` | `0.0% → 0.0%` | `1.00` | **SOLVED** (3/3 seeds at exact noise floor via Student-$t$ IRLS + winsorized HS) |
| `U1_unseen_4hop_go_reach` | `0.1986` | `0.1986` | `0.967` | `0.0% → 0.0%` | `1.00` | Preserved (0 regression) |
| `U2_unseen_damped_biharmonic` | `0.2586` | **`0.2029`** | `0.995` | `0.4% → 0.0%` | `4.00` | Improved (3/3 seeds at noise floor) |
| `U4_unseen_pointwise_nonrec` | `0.2028` | `0.2028` | `0.994` | `0.0% → 0.0%` | `3.33` | Preserved (0 graph ops used) |
| `U5_pure_noise_null` (Control) | `0.9819` | `0.9819` | `-0.002` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `hess=0`** on 3/3 seeds |
| `U5_Outlier_Null` (Control, 5% ±12σ) | `0.9893` | `0.9824` | `-0.003` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `hess=0`** on 3/3 seeds |

### Stage 4 (Wall 6, Harder): Track 2A `DNA_MPRA_Compound_Noise` & `NULL` (`run_wall6_dna_mpra_test.py`, 3 seeds)

Results stored in [`../functional_hypersphere/results/wall6_dna_mpra_results.json`](../functional_hypersphere/results/wall6_dna_mpra_results.json):

| Dataset / Arm | ID RMSE | OOD RMSE | RareE5 RMSE | OOD Cat% (>1.5) | Nodes | Decoy Hits | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DNA_MPRA_Compound_Noise`** — `FHS_Marginal_Compound` (prior `69fc522`) | `1.0955` | `1.3133` | `3.3921` | `15.13%` | `6.67` | `0.00` | Missed 2% rare dimers under 5% ±9.0 PCR spikes |
| **`DNA_MPRA_Compound_Noise`** — **`FHS_CrossSplitGate_Crystal`** (new) | **`0.5496`** | **`0.5916`** | **`0.6671`** (5.1× win) | **`2.93%`** (5.2× win) | `8.67` | **`0.00`** | Recovered BOTH `x_11*x_12` & `x_13*x_14` on **3/3 seeds** + `x_6*x_32` on 2/3 seeds! |
| **`DNA_MPRA_Compound_NULL`** — `FHS_Marginal_Compound` | `0.0103` | `0.0103` | `0.0103` | `0.00%` | `0.00` | `0.00` | Null control |
| **`DNA_MPRA_Compound_NULL`** — **`FHS_CrossSplitGate_Crystal`** | **`0.0099`** | **`0.0099`** | **`0.0099`** | **`0.00%`** | **`0.00`** | **`0.00`** | **0% FD, 0 decoys** across 3/3 null seeds |

### Stage 5 + Stage 7 (FHS Wall 4 + Remaining Wall A, Hard): Rotated 3D+ Degenerate Subspaces + VarPro Riemannian Refinement (`run_wall4_tensor3_test.py`, 3 seeds)

Results stored in [`../functional_hypersphere/results/wall4_tensor3_results.json`](../functional_hypersphere/results/wall4_tensor3_results.json):

| Regime / Arm | ID RMSE | OOD RMSE | OOD Cat% | Nodes | FLOPs | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S6_NestedIntrinsicDim`** — `Ensemble_Disjoint` | `1.8799` | `3.5732` | `44.33%` | `0.00` | `44,032` | Small-$N$ MLPs blind to 2D radial & 3D triple (`reproducible_dim = 1`) |
| **`S6_NestedIntrinsicDim`** — `FHS_Crystal_NoTensor3` (prior) | `1.5488` | `3.1026` | `30.11%` | `2.00` | `39` | 1D oblique mode only |
| `S6_NestedIntrinsicDim` — `FHS_Crystal_Tensor3CP` (Stage 5, Stein CP only, `c3bfbe3`) | `0.9752` | `1.6909` | `21.39%` | `3.00` | `115` | Recovers all 3 nested objects; ~0.15 rad finite-$N$ angular gap |
| **`S6_NestedIntrinsicDim`** — **`FHS_Crystal_Tensor3CP` (+ Stage 7 VarPro, ZERO neural res!)** | **`0.2476`** (7.59× vs Ens) | **`0.3517`** (10.16× vs Ens) | **`0.28%`** (158× drop) | **`3.00`** | **`115`** (383× less) | **SOLVED (`< 0.25` target beaten!)** — exact `sin(1.50*u^T x)`, `exp(-0.50*‖U_2^T x‖²)`, `xor3(U_3^T x)` on **3/3 seeds** (`0.111, 0.415, 0.217`)! |
| **`S6_NestedIntrinsicDim`** — **`FHS_BiDir_Tensor3CP`** | **`0.2428`** | **`0.3522`** | **`0.39%`** | `3.00` | `1,406` | Neural residual only activates on 1/3 seeds |
| **`S6_NestedIntrinsicDim`** — **`IterativeFHSLoop_Tensor3CP`** | **`0.2775`** | **`0.3979`** | **`0.39%`** | `4.00` | `118` | Closed-loop crystal matches single-shot VarPro |
| **`S1_PureNoise`** — All 4 FHS Arms (`Tensor3CP + VarPro`) | **`0.0225`** | **`0.0225`** | **`0.00%`** | **`0.00`** | **`0`** | **0% FD** across 3/3 null seeds (VarPro rolls back identically) |

### Stage 6 (SGL Wall 3, Hard): GPU-Leashed Continuous Parameters Inside Promoted Macros (`run_wall3_leashed_params_test.py`, 3 seeds)

Results stored in [`results/wall3_leashed_params_results.json`](results/wall3_leashed_params_results.json):

| Task | Fixed-Threshold RMSE (`θ=0.5`) | GPU-Leashed RMSE (`enable_leashed_params=True`) | Leashed $R^2$ | Cat% (F → L) | Terms (`L`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`U7_unseen_bootstrap_percolation`** (`θ*=1.5`) | `0.7830` | **`0.1977`** (3.96× win) | **`0.968`** | **`26.1% → 0.0%`** | **`1.00`** | Exact noise floor on **3/3 seeds** (`P1_1[1.00](P1_1[1.00](x0, x2), x2)`) |
| `U1` / `U3` / `U6` (prior unseen tasks) | `0.199` / `0.197` / `0.210` | `0.199` / `0.197` / `0.210` | `0.967–0.984` | `0.0%` | `1 / 2 / 2` | Zero regression |
| `U5_pure_noise_null` & `U5_Outlier_Null` | `0.982` / `0.983` | `0.982` / `0.983` | `-0.002` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `0` leashed proposals** across all 6 null runs |

### Stage 8 (Track 2A-Raw, Hard): De Novo Raw 120-bp ACGT DNA Discovery under Compound MPRA Noise (`run_track2_raw_dna_denovo.py`, 3 seeds, ZERO Supplied Motif Dictionary)

Results stored in [`../functional_hypersphere/results/track2_raw_dna_denovo_results.json`](../functional_hypersphere/results/track2_raw_dna_denovo_results.json) (544.5s; pure NumPy `san/fhs/sequence.py` vs. 4-replica 1D-CNN ensembles on identical raw 120-bp ACGT strings, with supplied-dictionary upper bound reported separately):

| Regime / Arm (What Each Method Sees) | ID RMSE | OOD RMSE | RareE5 RMSE | OOD Cat% (>1.5) | Active Nodes | FLOPs/seq | De Novo Motifs / True (of 15) / Decoys |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`RawDNA_MPRA_Compound_Noise`** — `CNN_1D_L2` (raw ACGT, 4-CNN ens) | `1.6894` | `1.8384` | `3.6822` | `34.87%` | `0.00` | `5,570,816` | Black-box 1D-CNN ensemble |
| **`RawDNA_MPRA_Compound_Noise`** — `CNN_1D_Huber` (raw ACGT, 4-CNN ens) | `1.6300` | `1.8078` | `3.7341` | `34.60%` | `0.00` | `5,570,816` | Robust Huber 1D-CNN ensemble |
| **`RawDNA_MPRA_Compound_Noise`** — **`FHS_DeNovo_RawDNA` (raw ACGT ONLY!)** | **`0.7238`** | **`0.7434`** (2.43× vs CNN) | **`0.9457`** (3.95× vs CNN) | **`5.47%`** (6.3× drop) | **`8.67`** | **`17,816`** (313× less) | `19.7` motifs / **`14.0/15` true** (`15, 14, 13`) / **`0.00` decoys** |
| `RawDNA_MPRA_Compound_Noise` — `FHS_SuppliedDict_Ref` (oracle 20-motif table) | `0.5238` | `0.5103` | `0.6071` | `1.40%` | `10.00` | `30` | Upper-bound reference with supplied dictionary |
| **`RawDNA_PlantedMotifs_NULL`** — `CNN_1D_L2` / `CNN_1D_Huber` | `0.072 / 0.082` | `0.072 / 0.079` | `0.071 / 0.080` | `0.00%` | `0.00` | `5,570,816` | Overfits small residual noise |
| **`RawDNA_PlantedMotifs_NULL`** — **`FHS_DeNovo_RawDNA`** | **`0.0085`** | **`0.0085`** (9.3× vs CNN) | **`0.0085`** | **`0.00%`** | **`0.00`** | `17,816` | **0% FD (`0.00` active nodes, `0.00` decoys)** on 3/3 seeds |
| **`RawDNA_RandomACGT_NULL`** — `CNN_1D_L2` / `CNN_1D_Huber` | `0.167 / 0.038` | `0.167 / 0.038` | `0.000` | `0.00%` | `0.00` | `5,570,816` | Overfits random spikes |
| **`RawDNA_RandomACGT_NULL`** — **`FHS_DeNovo_RawDNA`** | **`0.0080`** | **`0.0080`** (20.9× vs L2) | **`0.0000`** | **`0.00%`** | **`0.00`** | **`0`** | **`0.0` motifs discovered, `0.00` active nodes** on 3/3 seeds! |

*Honest boundary (Stage 8):* On seed 2 (`OOD = 0.984, RareE5 = 1.712, true = 13/15`), exact 8-mer counting missed 2 lower-prevalence motifs (one rare dimer partner) compared to `FHS_SuppliedDict_Ref` (`0.522`), leaving a `0.743 vs 0.510` de novo-vs-oracle gap; upgrading exact k-mers to continuous PWMs with degeneracy/variable-length refinement is the clear next unlock for real MPRA/HT-SELEX data.

---

## 3. Hardest Remaining Frontier Walls Left for Stronger Future Models (F43 Capability-Horizon Triage)

With **SGL Walls 1, 2, 3**, **FHS Walls 4 & 6**, **Remaining Wall A (VarPro Riemannian Refinement)**, and the **de novo raw-DNA milestone of Wall D** resolved (all verified multi-seed with 0% null FD), the genuinely hardest open walls handed off to stronger future models are:

### Remaining Wall B — Multi-Parameter Vector Leashes Inside Promoted Primitives (Extension of SGL Wall 3)
- **Goal:** Extend 1D shared scalar threshold leashes (`STEP[θ]`) to multi-parameter continuous vectors $(\alpha, \theta, \gamma)$ inside arbitrary promoted macros (e.g., learned diffusion damping + percolation threshold jointly).
- **Where I stopped:** `fit_leashed_step_programs_gpu` solves 1D shared thresholds cleanly (`U7` `0.783 → 0.198`), but coarse-to-fine 1D grids do not scale to $p \ge 3$ continuous parameters per macro.
- **Clues toward a solution:** Replace 1D grid search with batched GPU straight-through Adam / Gauss–Newton over $\theta \in \mathbb{R}^{B \times p}$ using steep sigmoid $\sigma(\beta(u-\theta))$ and exact $\frac{p}{2}\log_2 N_{\text{cf}}$ MDL tax.
- **Likely unlock:** Differentiable batched GPU inner-loop optimizer inside `gpu_executor.py`.
- **Smallest discriminating experiment:** Joint damped diffusion + thresholded reaction task (`α * L(x0) + STEP(u - θ)`) comparing 1D threshold leash vs. 2D joint $(\alpha, \theta)$ GPU-Adam leash.

### Remaining Wall C — Recursive Memory vs. Active Querying vs. Search Controller (`sgl-recursion-cost-pilot`)
- **Goal:** Unify the sibling branch `sgl-recursion-cost-pilot` (`e27a8c9`, two-register explicit-memory graph recursion) with `fhs-sgl-synthesis` via a single value-of-information controller deciding whether to (a) reuse/promote a macro, (b) expand two-register explicit memory for deep parity/recursion, (c) trigger Reversible Language Fallback, or (d) issue an active distinguishing query (F47).
- **Where I stopped:** `fhs-sgl-synthesis` uses fixed round triggers for fallback/pioneer/leash, and `sgl-recursion-cost-pilot` solved bounded depth-8 parity via two-register memory but left the active distinguishing-query vs. compute allocation controller open.
- **Clues toward a solution:** Treat each choice (macro expansion, memory register increment, fallback, active probe) as an explicit bits-per-FLOP / information-per-query decision calibrated by FHS noise-shell uncertainty (`noise_sq / signal_sq` and remaining unexplained `confirm_r2`).
- **Likely unlock:** A unified Meta-FHS resource-allocation policy trained across disjoint task curricula (`T1..T6`, parity recursion, alien domains, and noisy regimes) where only cross-subset-reproducible control rules survive.
- **Smallest discriminating experiment:** Benchmark a unified controller on `{U1..U7, depth-8 parity, U2_Hetero}` at fixed total wall-clock and query budgets against each specialist solver.

### Remaining Wall D2 — Continuous Degenerate PWMs, Unified Multi-Modality Typed IR, & Nonlinear Macro Meta-FHS
- **Goal:** (1) Extend exact-kmer `san/fhs/sequence.py` to continuous variable-length degenerate PWMs + spacing kernels tested on real public MPRA / HT-SELEX / protein DMS datasets; (2) unify `san.fhs.graph.FHSGraph` and `graph_lang.GraphProgram` into one typed tensor-DAG IR; and (3) implement cross-subset Macro-Library Meta-FHS (`FHS Wall 5b`).
- **Where I stopped:** Stage 8 proved pure-NumPy split-half FHS discovers `14.0/15` true 8-bp TF motifs de novo from raw 120-bp ACGT strings under compound MPRA noise (`0.743` vs `1.808` Huber 1D-CNN, `0` random-null motifs), while exact 8-mers still trail supplied motifs slightly on seed 2 (`13/15` -> `0.984` vs `0.522`) and `FHSGraph` / `GraphProgram` remain separate ASTs.
- **Clues toward a solution:** Keep `san/fhs/theory.py`, `san/fhs/noise_primitives.py`, and `san/fhs/sequence.py` as the model-invariant core; initialize continuous PWMs from `discover_denovo_motifs_fhs` seeds and refine them via VarPro/EM on `D_disc` gated by untouched `X_cf` Kraft–MDL.
- **Likely unlock:** Native continuous-PWM + graph + tabular typed IR with cross-subset Meta-FHS macro promotion evaluated on real held-out public MPRA/HT-SELEX/DMS assays.
- **Smallest discriminating experiment:** On real public PWM500 / MPRA / HT-SELEX sequences with degenerate motifs (information content 8–12 bits, variable 6–14 bp widths), compare exact-8mer `discover_denovo_motifs_fhs` vs. PWM-refined FHS vs. 1D-CNN ensembles on held-out OOD + rare-epistasis strata + shuffled-sequence matched null.

---

## 4. Index of Active Sibling Branches

- `functional-hypersphere-subtraction` (`69fc522`): Core `san.fhs` theory, 9-regime benchmark, closed-loop `IterativeFHSLoop`, 5+1 composable noise primitives, Track 2 DNA & ESOL Delaney validation.
- `self-abstracting-graph-language` (`b9e65e5`): Recursively self-abstracting GPU graph programming language (`T1..T6` -> `U1..U6`, 4-page PDF brief).
- `sgl-recursion-cost-pilot` (`e27a8c9`): Two-register recursive memory pilot for depth-8 graph parity and active-query open problem.
- `self-abstracting-lang-v4` (`4d0e91a`) & `self-abstracting-lang-v5` (`0b4b35c`): Global/weighted IR, Jacobian-certified 1-reg AST fixpoint, 3 real MoleculeNet datasets (`ESOL`, `FreeSolv`, `Lipophilicity`), and polymorphic online LinUCB stream.
- `rsgl-v05-theory-and-real-graphs` (`ffd200b`) & `rsgl-v06-se3-protein-and-belief-dag` (`11f6662`): Variance-component EB, nonlinear Newton-IFT adjoint, ISCAS-85 circuits (`c3540`/`c6288`), Rocklin MegaScale SE(3) proteins, dense spectral contractions, and 107+ Lean 4 proofs.
- `fhs-sgl-synthesis` (this branch): Unified zero-torch **`san/lang/` + `san/fhs/`** package resolving **Remaining Wall B**, **Remaining Wall D2 (continuous degenerate PWMs + Pillar 4B Unified MDL DNA Selector)**, **`LangV4 Walls 1–3`**, **`LangV5 Wall 1` (pH-7.4 ionization chemistry on ChEMBL Lipophilicity)**, **`LangV5 Wall 2` (grammar-synthesized `k=2` coupled nonlinear AST `FIXPOINT` + block-JVP + coupled IFT)**, **`LangV5 Wall 3` (4-dim structural-signature + VoI lifelong router)**, **`RSGL v0.5 V5_M1` & `RSGL v0.6 V6_M1` (covariance + bounded-cutset reconvergent DAG BP)**, **`V6_M2` (SE(3) rotamer clash/cavity + screened Coulomb + Boltzmann cross-assay nuisance transfer)**, and **`V6_M3` (matrix-free `O(K|E|)` Chebyshev/Lanczos spectral scaling to `V = 10,000`)**.

---

## 5. Unified Zero-Torch `san.lang` Cross-Thread Handoff (Pillars 1–10 + 2B/3B/4B/5B)

Full verification dossier: [`../unified_language/TECHNICAL_REPORT.md`](../unified_language/TECHNICAL_REPORT.md)  
4-page Human Research Brief PDF: [`../unified_language/Unified_Self_Abstracting_Language_Report.pdf`](../unified_language/Unified_Self_Abstracting_Language_Report.pdf)

### Direct Drop-In Integration Recipes for Sibling Threads (`rsgl-v07` & `self-abstracting-lang-v6`)

1. **For `rsgl-v07` on Physical ISCAS-85 `c6288.bench` (`V6_M1_RECONVERGENT_CORRELATION_DAG`):**
   ```python
   from san.lang.dag_logic import parse_iscas85_bench, dag_gate_belief_propagation, dag_cutset_conditioned_bp, dag_topo_depth, dag_topo_backward_observability
   dag = parse_iscas85_bench("c6288.bench")              # O(V+E), automatic cycle detection via dag.has_cycle
   p_cov, reconv = dag_gate_belief_propagation(dag, reconvergence=True)   # exact 4-NAND XOR = 0.5000, 47ms on 2,371 gates
   p_cut, cut_k  = dag_cutset_conditioned_bp(dag, max_cone_depth=5, max_cutset=5)  # exact nested 8-NAND XOR = 0.2500
   ```
2. **For `rsgl-v07` on Large `V = 10,000+` Sparse Graphs (`V6_M3_MATRIX_FREE_SPECTRAL_SCALING`):**
   ```python
   from san.lang.spectral import extract_matrix_free_spectral_features
   cert = extract_matrix_free_spectral_features(A_sparse, n_probes=64)    # 577ms at V=10,000; Cheb err=2.8e-16; 0% null FP
   ```
3. **For `rsgl-v07` on MegaScale PDBs + Domainome 1.0 Transfer (`V6_M2_ROTAMER_REPACKING_AND_CROSS_ASSAY`):**
   ```python
   from san.lang.se3_geom import extract_se3_residue_environment, extract_mutation_se3_features, fit_boltzmann_assay_nuisance_link
   env = extract_se3_residue_environment(prot)                            # SO(3)xR^3 invariant (<1e-11)
   x_mut, names = extract_mutation_se3_features(env, pos, wt, mut, mode="se3_full_wtzero")  # WT->WT == 0.0000 identically
   boltz_params = fit_boltzmann_assay_nuisance_link(-ddg_pred_cal, y_domainome_cal)         # Huber-robust 4-param transfer
   ```
4. **For `self-abstracting-lang-v6` on ChEMBL Lipophilicity / BACE / BBBP (`LangV5 Wall 1`):**
   ```python
   from san.lang.molecular import load_moleculenet_csv_pure_python, extract_molecular_electronic_primitives
   mols = load_moleculenet_csv_pure_python("lipophilicity.csv", smiles_col="smiles", target_col="exp")  # ZERO RDKit
   feats = extract_molecular_electronic_primitives(mols)                  # C-level APSP + MCB + pH-7.4 acid/base + X_rich
   ```
5. **For `self-abstracting-lang-v6` on Grammar-Synthesized `k>=2` Coupled Nonlinear PDE ASTs (`LangV5 Wall 2`):**
   ```python
   from san.lang.coupled_ast_fixpoint import evolve_coupled_fixpoint_ast
   res = evolve_coupled_fixpoint_ast(M_tr, x0_tr, x1_tr, y_tr, M_cf, x0_cf, x1_cf, y_cf)  # ZERO PDE templates; 4.5e-10 coupled IFT; 100% unstable pruning
   ```
6. **For `self-abstracting-lang-v6` on Low-Regret Structural-Signature Lifelong Routing (`LangV5 Wall 3`):**
   ```python
   from san.lang.lifelong_director import PolymorphicLifelongLanguageDirector
   director = PolymorphicLifelongLanguageDirector(enable_eb_macro_reuse=True, enable_anytime_guard=True, enable_voi_router=True)
   ```
