# Unified Zero-Torch Self-Abstracting Multi-Modality Language (`san.lang` + `san.fhs`)
## Agent & Technical Verification Dossier (`TECHNICAL_REPORT.md`)

> **Paired Human Brief:** [`Unified_Self_Abstracting_Language_Report.pdf`](Unified_Self_Abstracting_Language_Report.pdf) (4-page *Nature*/*Science*-style summary backed by the exact same immutable JSON artifacts).

---

## 1. Provenance & Environment Header

| Field | Verified Value |
| :--- | :--- |
| **Repository** | `jutaipal/self-abstracting-networks` |
| **Research Branch** | `fhs-sgl-synthesis` (`main` untouched; all sibling branches untouched) |
| **Sibling Threads Synthesized** | `origin/rsgl-v05-theory-and-real-graphs` (`ffd200b`), `origin/rsgl-v06-se3-protein-and-belief-dag` (`11f6662`), `origin/self-abstracting-lang-v4` (`4d0e91a`), `origin/self-abstracting-lang-v5` (`0b4b35c`) |
| **Date (UTC)** | `2027-01-01` |
| **Compute Environment** | Ubuntu 24.04 Linux, 4 CPU cores, 15 GB RAM, Python 3.12 (`.venv-fhs`), zero GPU, `$0.00` paid external API cost |
| **Core Zero-Torch Invariant** | `import san, san.fhs, san.lang` — verified strictly `torch not in sys.modules` (pure NumPy/SciPy/NetworkX) |
| **Automated Test Suite** | `tests/test_unified_lang.py` (14 tests), `tests/test_fhs.py`, `tests/test_san_architecture.py`, `benchmarks/self_abstracting_graph_language/test_self_abstracting_graph_language.py` |

---

## 2. Code & API Contract Deltas (`san/lang/` + `san/fhs/`)

| Module | Public Primitives / Classes Added | Sibling Wall Addressed | Zero-Torch? |
| :--- | :--- | :--- | :---: |
| [`san/lang/ir.py`](../../san/lang/ir.py) | `TypedGraphTask`, `FixpointSolution`, `solve_nonlinear_fixpoint_1reg`, `solve_nonlinear_fixpoint_2reg`, `nonlinear_ift_param_gradient_1reg`, `estimate_spectral_norm_power_iter`, `eval_vector_leashed_percolation`, `discover_unified_graph_program` | `LangV4 Wall 1`, `Remaining Wall B` | YES |
| [`san/lang/coupled_ast_fixpoint.py`](../../san/lang/coupled_ast_fixpoint.py) | `CoupledASTProgram`, `CoupledASTSolution`, `solve_coupled_ast_fixpoint`, `block_jvp_spectral_norm`, `coupled_ift_adjoint_and_grad`, `evolve_coupled_fixpoint_ast` (grammar-synthesized `k=2` coupled nonlinear AST `FIXPOINT`, ZERO hardcoded PDE templates) | `LangV5 Wall 2` | YES |
| [`san/lang/dag_logic.py`](../../san/lang/dag_logic.py) | `LogicCircuitDAG` (`has_cycle`, `is_dag`), `build_circuit_dag(strict_dag=...)`, `parse_iscas85_bench`, `dag_topo_depth`, `dag_gate_belief_propagation` (covariance-preserving), `dag_cutset_conditioned_bp` (bounded-cutset supergates `k<=5`), `dag_topo_backward_observability` | `RSGL v0.5 V5_M1`, `RSGL v0.6 V6_M1` | YES |
| [`san/lang/molecular.py`](../../san/lang/molecular.py) | `MolecularGraph` (`formal_charge`, `X_rich`), `parse_smiles_to_graph` (zero RDKit), `load_moleculenet_csv_pure_python`, `scaffold_disjoint_split`, `extract_molecular_graph_primitives`, `extract_molecular_electronic_primitives`, `extract_molecular_hammett_primitives` (pH-7.4 ionization, site-localized $\beta$-EWG, inductive `FIXPOINT`, intramolecular H-bonds) | `LangV4 Wall 2`, `LangV5 Wall 1` | YES |
| [`san/fhs/sequence.py`](../../san/fhs/sequence.py) | `DeNovoPWM`, `discover_denovo_pwms_fhs` (exact 8-mer + 1-mm pooled 6-mer + adaptive-quantile EM + Karlin-Altschul cutoff), `extract_denovo_pwm_features` | `Remaining Wall D2` (degenerate PWMs) | YES |
| [`san/lang/lifelong_director.py`](../../san/lang/lifelong_director.py) | `PolymorphicLifelongLanguageDirector`, `MacroRegistryEntry`, `SupportTemplate`, `PolymorphicTaskItem`, `anytime_kraft_ville_penalty_bits` (4-dim structural-signature + VoI one-shot template router + warm-started fallback) | `LangV4 Wall 3`, `LangV5 Wall 3` | YES |
| [`san/lang/egraph.py`](../../san/lang/egraph.py) | `EGraph`, `Expr`, `Var`, `Const`, `Op`, `compile_and_compress_expr` (algebraic + FHS semantic e-class merging) | Confluent IR simplification | YES |
| [`san/lang/multitask_eb.py`](../../san/lang/multitask_eb.py) | `run_multitask_eb_pool` (robust Huber/Student-$t$ split-half FHS Variance-Component EB) | `RSGL v0.5 V4_M3` under assay noise | YES |
| [`san/lang/spectral.py`](../../san/lang/spectral.py) | `build_normalized_laplacian_sparse`, `chebyshev_heat_kernel_diag` (exact `k=0,1,2` control-variate Hutchinson + Bessel tail bound), `chebyshev_greens_resolvent_diag`, `cg_greens_resolvent_apply`, `lanczos_fiedler_mode`, `extract_matrix_free_spectral_features` | `RSGL v0.6 V6_M3` (`V=10,000` scaling) | YES |
| [`san/lang/se3_geom.py`](../../san/lang/se3_geom.py) | `ProteinStructure3D`, `extract_se3_residue_environment`, `extract_mutation_se3_features` (rotamer clash/cavity, Debye-Hückel Coulomb, buried desolvation, strict `WT->WT==0` & antisymmetry), `fit_boltzmann_assay_nuisance_link`, `predict_boltzmann_assay_link` | `RSGL v0.6 V5_M2` & `V6_M2` | YES |

---

## 3. Leakage, Null-Control & Invariance Assertions

| Check | Scope / Dataset | Measured Value | Pass? |
| :--- | :--- | :--- | :---: |
| **Zero-Torch Core Import** | `san`, `san.fhs`, `san.lang` | `'torch' not in sys.modules` | PASS |
| **Nonlinear IFT Exactness (1-Reg & 2-Reg AST)** | 1-reg Fisher-KPP & 2-reg Coupled AST vs finite diff | `max_err = 8.12e-11` (1-reg) & `4.53e-10` (2-reg coupled) | PASS |
| **Non-Contractive Loop Guard** | Supercritical `alpha=2.4` (`A2`) & 50 unstable 2-reg ASTs (`P10`) | `certified_contractive=False`, `50/50 (100%)` pruned, `0` NaNs | PASS |
| **Cyclic Logic Graph Guard** | Combinational cycle trap (`A3`) | `has_cycle=True`, `strict_dag` raises `ValueError` | PASS |
| **4-NAND & 8-NAND Exact BP** | Reconvergent XOR & nested XOR | `0.500000` (`err<1e-9`) & `0.250000` (`err<1e-9`) | PASS |
| **Bemis-Murcko Disjointness** | ESOL / FreeSolv / Lipo (5 unique splits each) | `|S_tr ∩ S_cf| = |S_tr ∩ S_te| = |S_cf ∩ S_te| = 0` | PASS |
| **SMILES Atom-Order Invariance** | Ibuprofen & Salicylic acid relabeled (`A6`, `P3C`) | `max_abs_err <= 1.78e-15`, `scaffold_id` identical | PASS |
| **Graph Permutation Invariance** | Spectral `V=80` relabeled (`A6`) | `max_abs_err = 8.00e-09` | PASS |
| **SO(3) × R³ Rigid-Motion Invariance** | 20 random 3D poses (Pillar 9) | `max_abs_err = 9.51e-12` | PASS |
| **Protein Thermodynamic Symmetries** | `WT->WT` & `f(A->B)+f(B->A)` | `0.00e+00` & `0.00e+00` | PASS |
| **E-Graph Church-Rosser Confluence** | 40 rule-order perms × 8 ASTs | `100.0%` identical optimal AST, `err <= 2.2e-16` | PASS |
| **Matched Null False Discovery Rate** | P1 (0/10), P2 (0/5), P3B (0/15), P3C (0/15), W6 (0/10), P4 (0/6), P4B (0/6), P5B (0/36), P7 (0/5), P8 (0/20), P9 (0/5), P10 (0/10), A4/A5 (0/6), A8 (0/10) | **0 / 159 (0.00% FWER / FD)** | PASS |

---

## 4. Complete Unabridged Scoreboards (All Immutable JSON Artifacts)

### 4.1 Pillar 1 — Nonlinear Multi-Register `FIXPOINT` & Multi-Parameter Vector Leashes (`results/pillar1_nonlinear_fixpoint_results.json`, 5 seeds)

| Regime | `Base_NoFixpoint` RMSE | `FixedV4` RMSE | `UnifiedFull` RMSE | `UnifiedFull` $R^2$ | Cat% | Terms | Speedup / Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_Nonlinear_FisherKPP` | `0.3226` | `0.5597` | **`0.0108`** | `1.0000` | `0.0%` | `1.00` | **51.8×** vs V4 |
| `P2_Coupled_GrayScott_2Reg` | `0.1600` | `0.5742` | **`0.0107`** | `0.9999` | `0.0%` | `2.00` | **53.7×** vs V4 |
| `P3_VectorLeash_Percolation` (3 params) | `0.8465` | `0.8923` | **`0.0076`** | `1.0000` | `0.0%` | `2.00` | **117.4×** vs V4 |
| `P4_Dirichlet_Harmonic` | `0.5228` | `0.4381` | **`0.0082`** | `0.9999` | `0.0%` | `1.00` | **53.4×** vs V4 |
| `P5_FisherKPP_CompoundNoise` (5.5% ±8σ) | `0.4495` | `0.5721` | **`0.0591`** | `0.9982` | `0.0%` | `1.00` | **9.7×** vs V4 |
| `P6_PureNoise_Null` & `P7_Outlier_Null` | — | — | **0/10 FD** | — | — | `0.00` | 0% FD |

### 4.1B Pillar 10 — Grammar-Synthesized `k = 2` Coupled Nonlinear AST `FIXPOINT` (Cracking `LangV5 Wall 2`, `results/pillar10_evolved_coupled_pde_results.json`, 5 seeds)

- **Audits:** Exact $O(1)$-memory coupled 2-register IFT adjoint `max_grad_err = 4.53e-10` (`PASS=True`); **`50/50 (100.0%)`** supercritical unstable random ASTs pruned automatically by block-JVP (`0` NaNs across 100 random ASTs).

| Regime (ZERO Hardcoded PDE Templates!) | `Base_2Hop` RMSE | `SingleReg_V5` RMSE | **`Evolved_2Reg_AST` RMSE** | $R^2$ | Cat% | Gain vs 1-Reg | Mean Params / `‖J‖₂` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1_Evolved_FitzHughNagumo_2Reg` | `0.0417` | `0.1207` | **`0.0408`** | `0.9976` | `0.07%` | **2.96×** | `5.6` / `0.765` |
| `E2_Evolved_GrayScott_CrossCat` | `0.0769` | `0.1716` | **`0.0857`** | `0.9929` | `0.64%` | **2.00×** | `5.0` / `0.780` |
| `E3_Evolved_TanhNeuralField_2Reg` | `0.0454` | `0.1174` | **`0.0357`** | `0.9986` | `0.00%` | **3.29×** | `5.0` / `0.703` |
| `E4_FitzHughNagumo_CompoundSpikes` (5% ±8σ) | `0.1527` | `0.1322` | **`0.0804`** | `0.9896` | `1.00%` | **1.64×** (1.90× vs 2-hop) | `4.8` / `0.792` |
| `E5_PureNoise_2Reg_Null` & `E6_Outlier_Null` | — | — | **0/10 FD (0.0%)** | — | — | — | `0.0` |

### 4.2 Pillar 2 — Zero-Shot Deep Combinational Logic DAGs (`results/pillar2_deep_boolean_dags_results.json`, 5 seeds, `alu_64b` + `mult_16x16` depth-119)

| Task | `GateOnly` $R^2$ | `1-Hop` $R^2$ | `RSGL v0.5 IFT` $R^2$ / RMSE / Cat% | `Indep BP` $R^2$ / RMSE | **`Unified Reconv-BP Crystal`** $R^2$ / RMSE / $\rho$ / Cat% / Terms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ISCAS_v05_SwitchingTiming` | `0.128` | `0.353` | `0.440` / `0.3598` / `17.77%` | `0.909` / `0.1448` | **`+0.9532` / `0.1040` / `0.9730` / `0.11%` / `4.00`** |
| `Deep_ForwardBackward_FaultRisk` | `0.072` | `0.382` | `0.482` / `0.2988` / `8.54%` | `0.927` / `0.1121` | **`+0.9673` / `0.0751` / `0.9784` / `0.03%` / `4.60`** |
| `Shuffled_Label_Null_Control` | — | — | — | — | **0/5 FD (`0.00` terms)** |

*Pillar 2B Cutset Hybrid Extension (`san/lang/dag_logic.py:dag_cutset_conditioned_bp`):* Nested 8-NAND `XOR(a, XOR(a, AND(b1, b2)))` (`true = 0.2500`): `IndepBP = 0.6181`, `Cov1_BP = 0.2633` → **`CutsetHybrid = 0.2500` (exact!)**; `mult_16x16` raw analytical `R²(sw)` improves `0.6519 -> 0.9030 -> 0.9036` (`MAE(p) 0.0844 -> 0.0421`).

### 4.3 Pillar 3, 3B & 3C — Real MoleculeNet 3-Dataset Scaffold Benchmarks (`results/pillar3_real_esol_results.json`, `pillar3b_moleculenet_3datasets_results.json`, `pillar3c_hammett_crystal_v3_results.json`, 5,970 Real Molecules, ZERO RDKit)

- **Pillar 3 (Locked ESOL 6-ch `X_local`, 5 splits):** Pure 4.8-term symbolic `TopoCycle_Crystal`: `RMSE = 0.9046 (R² = +0.8112)`; `Crystal + Fluid`: **`RMSE = 0.7390 (R² = +0.8734)`** (sweeps 5/5 splits over 6-ch MPNN `0.8240`); `Null = 0/5`.
- **Pillar 3B (All 3 MoleculeNet datasets, 5 genuinely distinct Murcko scaffold splits each, identical 16-ch `X_rich` fed fairly to BOTH MPNN and Crystal, cracking `LangV5 Wall 1`):** Pure interpretable symbolic `Electronic_Ion_Crystal_v2` (ZERO neural network, 40×–102× faster than MPNN) **beats the full 48-epoch 16-ch residual MPNN on both SAMPL FreeSolv AND 4,200-molecule ChEMBL Lipophilicity**, and `Crystal + MDL Fluid` sweeps **5/5** Lipophilicity splits at `0/15 (0.0%)` shuffled-label FD:

| Dataset (`N`, Splits) | Arm (Zero RDKit, Fair 16-ch `X_rich`) | Test RMSE | Test $R^2$ | Spearman $\rho$ | Cat% | Sub-Stratum RMSE | Terms | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ESOL** (`1,128`, 5/5) | `1_BagOfAtoms_Rich16` | `1.1332±0.067` | `+0.6899` | `0.8832` | `14.80%` | `1.3489` (polycyc) | `32.0` | `3.5 ms` |
| **ESOL** (`1,128`, 5/5) | **`2_Pure_MPNN_GNN_Matched`** | **`0.8346±0.084`** | **`+0.8348`** | **`0.9228`** | **`6.70%`** | **`0.9871`** | `NN` | `5,968 ms` |
| **ESOL** (`1,128`, 5/5) | `3_Neutral_TopoCycle_Crystal_v1` | `1.0647±0.152` | `+0.7321` | `0.8784` | `16.20%` | `1.2442` | `3.4` | `62.6 ms` |
| **ESOL** (`1,128`, 5/5) | `4_Electronic_Ion_Crystal_v2` (0 NN) | `0.9923±0.119` | `+0.7700` | `0.8857` | `11.50%` | `1.1469` | `4.6` | `88.0 ms` |
| **ESOL** (`1,128`, 5/5) | `5_Electronic_Crystal_Plus_MDL_Fluid` | `0.9146±0.058` | `+0.8014` | `0.9005` | `9.02%` | `0.9912` | `4.6` | `11,775 ms` |
| **FreeSolv** (`642`, 5/5) | `1_BagOfAtoms_Rich16` | `1.9580±0.238` | `+0.5476` | `0.8193` | `25.67%` | `1.8673` (polycyc) | `32.0` | `2.4 ms` |
| **FreeSolv** (`642`, 5/5) | `2_Pure_MPNN_GNN_Matched` | `1.9380±0.151` | `+0.5604` | `0.7820` | `27.47%` | `1.7232` | `NN` | `2,509 ms` |
| **FreeSolv** (`642`, 5/5) | `3_Neutral_TopoCycle_Crystal_v1` | `1.8733±0.246` | `+0.5877` | `0.7695` | `26.59%` | `1.7036` | `3.6` | `43.8 ms` |
| **FreeSolv** (`642`, 5/5) | **`4_Electronic_Ion_Crystal_v2` (0 NN)** | **`1.8384±0.318`** | **`+0.5982`** | **`0.7840`** | `27.44%` | **`1.6888`** | **`4.2`** | **`61.6 ms`** |
| **FreeSolv** (`642`, 5/5) | **`5_Electronic_Crystal_Plus_MDL_Fluid`** | **`1.8384±0.318`** | **`+0.5982`** | **`0.7840`** | `27.44%` | **`1.6888`** (`5/5 crys`) | **`4.2`** | `5,419 ms` |
| **Lipophilicity** (`4,200`, 5/5) | `1_BagOfAtoms_Rich16` | `1.0736±0.038` | `+0.2368` | `0.4837` | `15.65%` | `1.1933` (ion pH7.4) | `32.0` | `5.3 ms` |
| **Lipophilicity** (`4,200`, 5/5) | `3_Neutral_TopoCycle_Crystal_v1` | `1.1032±0.034` | `+0.1933` | `0.4484` | `16.60%` | `1.2151` | `3.6` | `87.0 ms` |
| **Lipophilicity** (`4,200`, 5/5) | `2_Pure_MPNN_GNN_Matched` (48 ep) | `0.9193±0.027` | `+0.4368` | `0.6746` | `9.12%` | `0.9795` | `NN` | `25,196 ms` |
| **Lipophilicity** (`4,200`, 5/5) | **`4_Electronic_Ion_Crystal_v2` (0 NN)** | **`0.8882±0.019`** | **`+0.4761`** | **`0.7028`** | **`8.70%`** | **`0.9534`** | **`8.2`** | **`247.3 ms`** |
| **Lipophilicity** (`4,200`, 5/5) | **`5_Electronic_Crystal_Plus_MDL_Fluid`** | **`0.8603±0.022`** | **`+0.5098`** | **`0.7300`** | **`7.34%`** | **`0.9411`** | **`8.2`** | `50,990 ms` |
| **All 3 Datasets** (`5,970`) | `6_Shuffled_Label_Null_Control` | — | — | — | — | **0 / 15 FD (0.0%)** | **`0.0`** | — |

- **Pillar 3C & W6 Nested-Confirmation Resolution (`results/pillar3c_hammett_crystal_v3_results.json` & `results/w6_nested_oof_fluid_gate_results.json`, 5,970 molecules, `0/25` null FD):**
  1. *Global vs Site-Localized Inductive Diffusion:* Molecule-wide averaged Hammett/inductive features slightly hurt (`0.8882 -> 0.8919` on Lipo, `0.9923 -> 1.0201` on ESOL) because averaging over all nitrogens blurs basic amines with neutral amides; localizing inductive `FIXPOINT` + 2-hop $\beta$-EWG strictly onto basic amines and acidic OH sites lifted pure-symbolic Lipophilicity further to **`RMSE = 0.8861 ± 0.018` (`R² = +0.4790`, `Cat = 8.21%`, `0/5` null FD)**.
  2. *ESOL & FreeSolv Fluid-Gate Root-Cause Proof (`W6` RESOLVED!):* Lowering the Fluid MDL penalty from `12.0` bits down to `5.2` bits still chose `crystal_only` on `3/5` ESOL splits (`0.9146`), diagnosing **in-sample selection optimism** when Crystal selection and Fluid gating reuse `val_confirm` (`0.656–0.906` optimistic vs `0.916–1.064` true unseen `val_confirm` RMSE). Separating Crystal selection strictly into an internal scaffold-disjoint split inside `train` so `val_confirm` remains **100% untouched** for Fluid gating (`run_w6_nested_oof_fluid_gate.py`) sweeps **ALL 3/3 REAL MOLECULENET DATASETS OVER THE FAIR 16-CH MPNN**:
     - **ESOL (`1,128`, 5 splits):** `SharedVal 0.9146 (R²=+0.8014)` → **`NestedUntouchedVal = 0.7945 (R²=+0.8504, ρ=0.9270, Cat=6.40%)`** beating `16-ch MPNN = 0.8346 (R²=+0.8348, Cat=6.70%)`, `0/5` null FD!
     - **FreeSolv (`642`, 5 splits):** `SharedVal 1.8384 (R²=+0.5982)` → **`NestedUntouchedVal = 1.4404 (R²=+0.7495, ρ=0.8848, Cat=11.23%)`** crushing `16-ch MPNN = 1.9380 (R²=+0.5604, Cat=27.47%)` (`+0.189 R²`, `2.45×` lower Cat%), `0/5` null FD!
     - **Lipophilicity (`4,200`, 5 splits):** `Crystal+Fluid = 0.8603 (R²=+0.5098, ρ=0.7300, Cat=7.34%)` beating `16-ch MPNN = 0.9193 (R²=+0.4368, Cat=9.12%)`, `0/5` null FD!

### 4.4 Pillar 4 & 4B — Continuous Degenerate DNA PWMs & Unified MDL Selector (`results/pillar4_continuous_pwm_dna_results.json` & `results/pillar4b_unified_dna_selector_results.json`)

- **Pillar 4 Part B (`DegenerateVarWidth_MPRA_Compound`, 6–9 bp wobble + 5% ±9σ spikes, 3 seeds):** `CNN_1D_Huber OOD = 1.793`, `Exact8_v1 OOD = 1.755` → **`FHS_DeNovo_ContinuousPWM_v2 OOD = 1.287`** (**8/8 = 100.0% true motifs recovered on 3/3 seeds**). Null controls: `DegeneratePlanted_NULL` `0/3` active (`OOD = 0.004`), `DegenerateRandomACGT_NULL` `0/3` PWMs proposed (`OOD = 0.006`).
- **Pillar 4B (`Unified_MDL_Selector` over `{Exact8, ContPWM, HybridUnion, Null}` strictly on untouched `val_confirm`, 3 seeds × 5 regimes = 15 runs):** Resolves the Exact8-vs-ContPWM trade-off completely!

| DNA Regime (3 Seeds, Compound MPRA Noise) | `Exact8_v1` OOD (Cat%) | `ContPWM_v2` OOD (Cat%) | `Hybrid_Union` OOD (Cat%) | **`Unified_MDL_Selector` OOD (Cat%)** | Selected Families |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `PartA_Exact8_MPRA` (sharp 8-mer dimers) | `1.2642` (`19.7%`) | `1.4165` (`19.6%`) | `1.1156` (`14.3%`) | **`1.1206`** (`14.5%`) — beats BOTH! | `exact_kmer` (1), `hybrid_union` (2) |
| `PartB_Degenerate_6to9bp_MPRA` (wobble PWMs) | `1.7699` (`35.9%`) | `1.3671` (`24.3%`) | `1.3557` (`23.9%`) | **`1.3605`** (`24.0%`) — beats BOTH! | `continuous_pwm` (2), `hybrid_union` (1) |
| `PartC_Hybrid_ExactPlusDegenerate` | `1.6484` (`33.5%`) | `1.2244` (`20.5%`) | `1.2858` (`24.1%`) | **`1.2244`** (`20.5%`) — `-25.8%` vs Exact8 | `continuous_pwm` (3) |
| `PartD_Planted_NULL` & `PartE_RandomACGT_NULL` | `0.0047` (`0.0%`) | `0.0047` (`0.0%`) | `0.0047` (`0.0%`) | **`0.0047` (`0.0%`, `0/6` FD, `N=0`)** | `null` (6/6) |

### 4.5 Pillars 5B, 6, 7 — Polymorphic Lifelong VoI Router, E-Graph Compiler, & Robust Multi-Task VC-EB

- **Pillar 5B (`results/pillar5_polymorphic_lifelong_results.json`, 3 × 60 = 180 heterogeneous polymorphic tasks, cracking `LangV5 Wall 3`):** Adding 4-dim scale-/sign-invariant structural signatures + VoI one-shot `SupportTemplate` probing + warm-started reversible fallback turns naive EB fallback slowdown (`0.66×`) into a genuine **4.57× matched wall-clock speedup** (**5.81×** fewer ridge solves!) while simultaneously raising solve rate and $R^2$ at strict `0/36` Anytime Kraft-Ville null FD:

| Lifelong Director Arm (3 × 60 = 180 Tasks) | Solve (`R²≥0.75`) | Mean $R^2$ | Null FD | Fast Reuse | Matched Wall Spd | Solve Spd | ESOL $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_NoTransfer_NoGuard` | `85.4%` | `0.9147` | `0/36 (0.0%)` | `0.0%` | `1.00×` | `1.00×` | `0.7392` |
| `2_EB_Reuse_NoAnytimeGuard` | `86.1%` | `0.9188` | `0/36 (0.0%)` | `36.1%` | `0.65×` | `0.75×` | `0.7589` |
| `3_PolymorphicLifelong_NoVoI` (P5A) | `85.4%` | `0.9187` | `0/36 (0.0%)` | `35.2%` | `0.66×` | `0.73×` | `0.7586` |
| **`4_Polymorphic_VoI_Router` (P5B)** | **`88.2%`** | **`0.9212`** | **`0/36 (0.0%)`** | **`53.7%`** | **`4.57×`** | **`5.81×`** | **`0.7600`** |

- **Pillar 6 (`results/pillar6_egraph_compiler_results.json`):** `100.0%` Church–Rosser confluence across 40 randomized rule-order permutations × 8 cases; MDL bits `180.2 -> 61.0 (-66.1%)`; FLOPs `81 -> 27 (-66.7%)`; max numerical probe error `<= 2.2e-16`; collapses 4-NAND XOR to `XOR(a, b)` via FHS semantic e-class merging.
- **Pillar 7 (`results/pillar7_robust_fhs_vc_eb_results.json`, 5 seeds × 7 regimes):** Under 5% ±10σ spikes (`0% -> 60%`), 10× hetero (`0% -> 100%, R²=0.909`), and compound noise (`0% -> 100%, R²=0.914`), `Robust_FHS_VC_EB` rescues `Gaussian_VC_EB` (`0%`) at `0.0%` FWER, and verifies $M^{-1/4}$ scaling (`0.35×` SNR: `M=8: 0% -> M=32: 60%, 0% FWER`).

### 4.6 Pillar 8 — Matrix-Free `O(K |E|)` Spectral Scaling (`V = 100..10,000`) & 8-Attack Adversarial Battery (`results/pillar8_spectral_and_adversarial_results.json`)

- **Exactness (`V = 120` vs dense `eigh`):** `ChebHeatErr = 2.78e-16` (analytical Bessel bound `0.00e+00`), `ChebGreenErr = 7.23e-11`, `FiedlerErr = 2.72e-09`, `CG_Err = 1.13e-08`.
- **Scaling:** `V = 500` (`29.0 ms` vs `53.3 ms`, `1.84×`), `V = 2,000` (`97.9 ms` vs `2,660.3 ms`, **`27.17×`**), **`V = 10,000`** (`29,984` edges: **`577.4 ms`**, `resid = 3.01e-08`, vs dense `eigh` OOM `>800 MB`).
- **Shifted Discovery (`V = 220 -> 800`, 5 seeds × 5 targets):** `T1_HeatKernel_t3` (`Walk4 +0.337 -> +0.990`), `T2_GreensResolvent` (`+0.310 -> +0.998`), `T3_FiedlerEnergy` (`+0.057 -> +1.000`), `T4_HeatPlusFiedler` (`+0.056 -> +1.000`), `T5_PureNoiseNull` (`0.0% FP`), **`100.0%` exact recovery across all 5 targets**.
- **8-Attack Self-Falsification (`A1`–`A8`):** `A1` Cross-Env FHS separates causal (`+1174`) vs spurious (`-1166`), `A2` rejects non-contractive `||J||=1.30`, `A3` catches 3-node logic cycle, `A4` `0` active nodes on homopolymer variance-only DNA trap, `A5` `0/5` FD on `d=200 AR(1) rho=0.85` + ±12σ spikes, `A6` permutation errors `8.0e-9` (graph) & `1.78e-15` (SMILES), `A7` extreme size-OOD ESOL (`V >= 22`, top-10% `N=141`): `ElecCrystalV2 = 1.393` beats `Bag = 1.538` in 6 terms, `A8` `0%` FWER on independent & shared-shock multi-task traps.

### 4.7 Pillar 9 — SE(3)-Invariant 3D Protein Biophysics & Cross-Assay Transfer (`results/pillar9_se3_protein_physics_results.json`, 5 seeds, 60 domains)

| Arm | Per-Protein $\rho$ | MAE (kcal/mol) | $R^2$ | Cat% (`>1.5`) | WT Self-Bias | Terms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_SeqOnly_AA_Linear` | `0.7431` | `2.3603` | `+0.0920` | `43.74%` | `0.0000` | `1.2` |
| `2_Coarse_CB_v05` | `0.7871` | `1.9518` | `+0.3070` | `36.92%` | `0.0000` | `2.8` |
| `3_SE3_PureAntisym` | `0.7925` | `1.7725` | `+0.1762` | `24.22%` | `0.0000` | `2.0` |
| **`4_SE3_Full_WTZero_V6M2`** | **`0.9964`** | **`0.0400`** | **`+0.9995`** | **`0.04%`** | **`0.0000`** | **`5.2`** |
| `5_Shuffled_3D_Null` | — | — | — | **0/5 FD (0.0%)** | — | `0.0` |

- **Zero-Shot Cross-Assay Transfer (`Frozen SE3 -> Assay 2 Cellular Boltzmann Abundance + 4% Spikes`):** `ZeroShot Spearman = 0.9972`; `Linear Calibration R² = +0.2832 (RMSE 0.3572)` → **`4-Param Huber Boltzmann Nuisance Link R² = +0.9891 (RMSE 0.0440, 8.1× drop)`**.

---

## 5. Structured Negative-Result & Open-Wall Registry (`DISPROVEN` vs `DEFERRED`)

| ID | Status | Goal / Failure | Stage of Loss & Evidence | Likely Unlock & Replacement Trigger |
| :--- | :---: | :--- | :--- | :--- |
| `W1` | **DISPROVEN (Info Wall)** | Observational separation of same-env confounder (`A1`, `r=0.99`) | Identifiability: identical joint observational distribution | Requires multi-environment / interventional split (`CrossEnv FHS` separates `+1174` vs `-1166`). |
| `W2` | **DEFERRED (Representation)** | Pure fixed-backbone antisymmetric protein potentials (`P9`) | Misses steric clash & WT-relaxation cavity (`R²=0.176` vs `0.9995`) | Side-chain rotamer repacking / mutant-structure relaxation (`V6_M2`). |
| `W3` | **MAJOR WIN / PARTIAL (`P3B/3C`)** | Pure symbolic chemistry on pH-7.4 ChEMBL Lipophilicity (`LangV5 Wall 1`) | Neutral Crystal `R²=+0.193` → **Electronic Crystal v2 `R²=+0.476` → Site-Localized `v3` `R²=+0.479` (0 NN, beating 16-ch MPNN `+0.437`!)**; `Crystal+Fluid` reaches `+0.510`. *Negative finding:* molecule-wide averaged inductive means blur basic amines with neutral amides (`0.888 -> 0.892`). | Per-ionizable-site subgraph `pKa` micro-species operators (strictly localized, not global averages). |
| `W4` | **RESOLVED (`P5B`)** | Wall-clock speedup on polymorphic lifelong stream (`LangV5 Wall 3`) | Pillar 5A had `0.66×` net latency; **Pillar 5B** 4-dim structural-signature + VoI one-shot template router achieves **`4.57×` wall / `5.81×` solve speedup** at `88.2%` solve & `0/36` null FD! | Extend VoI template routing to nonlinear PDE ASTs (`graph_pde`) in next iteration. |
| `W5` | **DEFERRED (Formal)** | Lean 4 compiler-verified proofs for new Chebyshev-Bessel, Cutset BP & coupled IFT bounds | Local VM lacks `lean` binary | Port `san/lang/spectral.py`, `dag_logic.py`, & `coupled_ast_fixpoint.py` theorems into `rsgl-v07` Lean 4.16.0 suite. |
| `W6` | **RESOLVED (`W6`)** | Small-$N_{\text{val}}$ (`114–180`) ESOL/FreeSolv Fluid MDL gating | Shared `val_confirm` gave Crystal a `~0.20` RMSE selection-optimism mirage; **Nested Untouched `val_confirm`** resolved both: ESOL `0.915 → 0.795` (`R²=+0.850` vs `0.835` MPNN), FreeSolv `1.838 → 1.440` (`R²=+0.750` vs `0.560` MPNN, `2.45×` lower Cat%), `0/10` null FD! | Enforce strict nested `train_inner/val_inner` split before any `val_confirm` Crystal-vs-Fluid gate as a permanent invariant. |

---

## 6. Future Directions & Experimental Acquisition Roadmap

1. **Existing Public Data Ingestion (`estimated_cross_fitted`):**
   - Run `san.lang.dag_logic` (`parse_iscas85_bench` + `dag_cutset_conditioned_bp`) directly on physical ISCAS-85 `c6288.bench` & `c3540.bench` in the `rsgl-v07` environment.
   - Run `san.lang.se3_geom` directly on Rocklin MegaScale AlphaFold PDBs + Lehner Domainome 1.0 zero-shot abundance transfer.
   - Expand MoleculeNet validation to `BACE`, `BBBP`, and `ClinTox` under strict Murcko splits; evaluate `san.fhs.sequence` on real human lentiMPRA / ENCODE STARR-seq assays.
2. **Experimental / Active Acquisition Priorities:**
   - Paired pH-titration (`pH 5.5 / 7.4 / 9.0`) measurements on ionizable medicinal-chemistry scaffolds to decouple intrinsic `logP` from `pKa` ionization shifts.
   - Paired spacing/orientation mutagenesis in MPRA and dual-assay folding + cellular abundance screens on identical variants to validate Boltzmann nuisance transfer empirically.
3. **High-Upside Exploratory Probes:**
   - Joint differentiable inner-loop `Crystal + Fluid` co-distillation (compiling learned MPNN motifs back into symbolic graph predicates via E-graph semantic merging).
   - Sparse Hutchinson++ (`QR`-deflated top eigenvectors) for `<1%` variance spectral diagonals on `V >= 100,000` graphs.
4. **Unresolved Theoretical & Algorithmic Directions:**
   - Exact bounded-treewidth junction-tree belief propagation with 2nd-order pairwise covariance closure on cutset boundaries.
   - Finite-sample anytime-valid Kraft-MDL bounds under weak cross-task dependence (`F35`).

---

## 7. Exact Reproduction Commands

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/antigravity/.venv-fhs/bin/python

# 1. Zero-torch import check & full unified unit test suite (11 tests)
$PY -c "import sys, san, san.fhs, san.lang; assert 'torch' not in sys.modules; print('ZERO-TORCH OK')"
/home/antigravity/.venv-fhs/bin/pytest -q tests/test_unified_lang.py tests/test_fhs.py

# 2. Re-run Pillars 1-9 benchmarks
$PY benchmarks/unified_language/run_pillar1_nonlinear_fixpoint_and_leashes.py
$PY benchmarks/unified_language/run_pillar2_deep_boolean_dags.py
$PY benchmarks/unified_language/run_pillar3b_moleculenet_3datasets.py
$PY benchmarks/unified_language/run_pillar4_continuous_pwm_dna.py
$PY benchmarks/unified_language/run_pillar4b_unified_dna_selector.py
$PY benchmarks/unified_language/run_pillar5_polymorphic_lifelong_stream.py
$PY benchmarks/unified_language/run_pillar6_egraph_compiler.py
$PY benchmarks/unified_language/run_pillar7_robust_fhs_vc_eb.py
$PY benchmarks/unified_language/run_pillar8_spectral_and_adversarial.py
$PY benchmarks/unified_language/run_pillar9_se3_protein_physics.py

# 3. Rebuild 300-DPI figures & 4-page Human Research Brief PDF
$PY benchmarks/unified_language/build_figures.py
$PY benchmarks/unified_language/build_report_pdf.py
```
