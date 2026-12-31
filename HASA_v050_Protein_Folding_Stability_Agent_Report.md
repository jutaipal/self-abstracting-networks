# H-ASA v0.5.0 Zero-Shot Protein Folding Stability — Agent & Technical Verification Dossier

> **Paired Human Brief:** [`HASA_v050_Protein_Folding_Stability_Report.pdf`](HASA_v050_Protein_Folding_Stability_Report.pdf) (4-page *Nature*-style Research Brief)
> **Immutable Numerical Backings:** `results/protein_stability_v050/{split_manifest,step3_mgnify_dg_vs_ddg,step4_hasa_results,step5_domainome_transfer,step6_experimental_direction}.json`

---

## 1. Structured Provenance Header

| Field | Exact Value |
|---|---|
| Repository | `jutaipal/self-abstracting-networks` |
| Starting Tag / Base Commit | `hasa-v0.5.0` (`2ae6d7962df09a35cabfadadf5a36a3cb5887336`, `h-asa-recursive-director`) |
| Isolated Research Branch | `protein-folding-hasa-v050` |
| `HASA_VERSION` | `0.5.0` |
| Existing Test Suite Status | `116/116` passed (`tests/` + `test_unified_self_abstractor_api.py`, zero core SAN/H-ASA regressions) |
| Hardware | 1× NVIDIA GeForce RTX 3060 (12 GB VRAM), Intel Core i9-13900KS (32 threads), 156 GB RAM |
| Random Seed | `42` (deterministic split, bootstrap `n=1000`, multi-seed neural ensembles `42 + 101*s`) |
| Paid API Cost | `$0.00` (100% local GPU/CPU execution) |
| Raw `megascale_train0.parquet` SHA-256 | `d12e8a865e52fc9a` |
| Raw `megascale_val0.parquet` SHA-256 | `2fb0c40731275cc1` |
| Raw `megascale_test0.parquet` SHA-256 | `143813ce81bfefb7` |
| Raw `mgnify_dmsv4_splits.csv` SHA-256 | `f0e146fab1e2fd32` |
| Raw Domainome Table 2 SHA-256 | `d51e28772201eb05` |
| Pretrained Backbone (Local) | `facebook/esm2_t33_650M_UR50D` (WT-masked marginal & sequence embeddings) |
| Strict Vault Split Counts | `train`: 160 WTs / 31 SFs / 141,703 muts · `val_screen`: 45 / 19 / 41,267 · `val_confirm`: 43 / 19 / 41,043 · `test_locked`: 50 / 25 / 47,218 |
| Auxiliary Transfer Vault | Domainome 1.0: 521 domains (509 strictly 8-mer disjoint from MegaScale `train`), 535,051 missense variants, **0 training labels** |

---

## 2. Code & API Contract Deltas

- **Core library untouched:** Zero modifications to `san/`, `self_abstractor_api.py`, `tests/`, or `main`. Default API compatibility and all 116 existing tests remain 100% green.
- **New reproducible experiment suite** (`experiments/protein_stability_v050/`):
  - `eval_utils.py`: Shared F45 + Overfit/Memorization Detector + 1,000-resample superfamily bootstrap CI evaluator.
  - `step1_splits_and_audit.py`: BLOSUM62 global + local homology clustering & 4-way strict disjoint vault builder.
  - `step2_extract_features.py`: WT-identity-free 3D AlphaFold PDB structural biophysics + Miyazawa–Jernigan contact energy + WT-masked ESM-2 650M features + train-only PCA + separated proteolysis nuisance matrix.
  - `step3_mgnify_dg_vs_ddg.py`: Leak-purged MGnify absolute $\Delta G$ training + MegaScale $\Delta G$ & exact finite-difference $\Delta\Delta G$ zero-shot transfer.
  - `step4_hasa_v050_main_and_ablations.py`: Full H-ASA v0.5.0 orchestrator (`Tier0Gatekeeper`, `StrategicMetaAuditor`, `2A/2B/2C/2D`, `Tier 3`), all locked MegaScale ablations, Red Plenty mixer, Kantorovich–Novozhilov checks, and GIGO stress test.
  - `step5_domainome_transfer.py` & `step5b_protease_only_and_audit.py`: Zero-label Domainome 1.0 transfer & naive vs. broad/protease-only nuisance-factorization ablations.
  - `step6_experimental_direction_and_audit.py`: Real cross-fitted oblique residual projections on `val_confirm` + `ExperimentalDirectionHead` + Weitzman Pandora's Box ranking.
  - `step7_generate_figures.py` & `step7_build_nature_pdf.py`: 300-DPI figures and 4-page *Nature*-style PDF generator.

---

## 3. Leakage, Null-Control & Security Assertions

| Integrity Check | Status | Quantitative Evidence |
|---|---|---|
| Blindness Guardrail (no prior transcripts/reports/precomputed preds) | **PASS** | Only raw MegaScale parquets/PDBs, `mgnify_dmsv4_splits.csv`, Domainome Table 2, and local `facebook/esm2_t33_650M_UR50D` accessed. |
| Raw MegaScale Split Leakage Audit | **REPAIRED** | Raw `test0` vs `train0` had 4 shared `WT_cluster`s, 19 WTs $\ge 30\%$ global BLOSUM62 ID (max `0.6081`, local score `232.0`, e.g., SH3 circular permutants `1TUD`/`6SCW` 73.8% max-len ID). Raw `val0` vs `train0` had Pin1 WW `2M8I`/`2KCF` at `81.4%`. Raw `test0` vs `val0` had Villin `3MYC`/`1VII` at `55.6%`. |
| Repaired 4-Way Superfamily Disjointness | **PASS** | `0` shared `WT_name`, `0` shared `WT_cluster`, `0` shared unified superfamilies, `0` homology edges across all 6 split pairs. Max cross-split local BLOSUM62 score: `62.0` (`train` vs `test_locked`), `48.5` (`val_screen` vs `test_locked`), `50.5` (`val_confirm` vs `test_locked`). |
| Train-Only Feature Scaling & PCA | **PASS** | ESM-2 masked hidden PCA (`top-8 variance = 29.49%`), `X_asa` scales, state scalers, and `w_esm_zs` fit strictly on `train` split only. |
| MGnify Cross-Dataset Purge | **PASS** | `222` MGnify train sequences purged for sharing any 8-mer with MegaScale `val_screen`, `val_confirm`, or `test_locked` WTs (`34,778` clean train seqs retained). |
| Domainome 1.0 Zero-Label Isolation | **PASS** | `0` Domainome labels used for training, scaling, PCA, or fusion weights; `509/521` domains strictly 8-mer disjoint from MegaScale `train`. |
| GIGO / F31 Echo & Active-Doubt Stress Test | **PASS** | Synthetic `F31_Echo_Duplicate` caught (`is_f31_echo_chamber=True`); `Poisoned_Inverted_EKI` rejected (`accepted=False`); champion unaffected (`cfMAE=0.4982`). |
| Physical Symmetry Invariants (`HASA_Full_v050`) | **PASS** | WT self-mutation bias `= 0.000000`, forward/reverse antisymmetry MAE `= 0.000000` (exact to machine precision). |

---

## 4. Complete Unabridged Scoreboards

### 4.1 MegaScale Locked Test Vault (`test_locked`: 50 unseen proteins, 25 superfamilies, 47,218 mutations)

| Model / Ablation | Prot MAE [95% CI] | Prot ρ [95% CI] | Pooled MAE | Pooled RMSE | Pooled R² | NLL (bits) | Cov90 | Cat% (\|e\|>2) | DetAUROC | StabRec (>0) | SelfBias | Antisym MAE | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Null_TrainMean` | 0.8006 [0.7755, 0.8249] | 0.0000 [0.0000, 0.0000] | 0.8035 | 1.0227 | -0.0029 | 2.079 | — | 5.42% | 0.500 | 0.0% | 0.775386 | 1.550771 | 0.00 |
| `Baseline_BLOSUM62_Affine` | 0.7822 [0.7555, 0.8079] | 0.1563 [0.1107, 0.1974] | 0.7847 | 1.0054 | 0.0306 | 2.055 | — | 5.10% | 0.500 | 0.0% | 0.630795 | 1.547979 | 0.00 |
| `Baseline_KyteDoolittle_ZeroInt` | 0.8723 [0.8209, 0.9275] | 0.2988 [0.2648, 0.3404] | 0.8920 | 1.2158 | -0.4177 | 2.329 | — | 11.21% | 0.500 | 68.5% | 0.000000 | 0.000000 | 0.00 |
| `Baseline_3D_MiyazawaJernigan` | 0.8434 [0.7937, 0.8966] | 0.3626 [0.3258, 0.4072] | 0.8623 | 1.1711 | -0.3153 | 2.275 | — | 10.08% | 0.500 | 78.5% | 0.000000 | 0.000000 | 0.00 |
| `Published_ESM2_650M_ZeroShot_LLR` | 0.6969 [0.6526, 0.7467] | 0.4454 [0.3609, 0.5152] | 0.7056 | 0.9559 | 0.1238 | 1.982 | — | 5.06% | 0.500 | 29.1% | 0.000000 | 0.000000 | 0.00 |
| `CrossDataset_MGnify_dG_ZeroShot` | 0.7303 [0.6713, 0.7999] | 0.5568 [0.5119, 0.6057] | 0.7453 | 1.0638 | -0.0852 | 2.136 | — | 8.00% | 0.500 | 79.6% | 0.000000 | 0.000000 | 33.67* |
| `Crystal_SymbolicSP_3DPhysicsOnly` | 0.6604 [0.6267, 0.7015] | 0.5111 [0.4759, 0.5504] | 0.6752 | 0.9458 | 0.1423 | 1.772 | 0.880 | 5.62% | 0.800 | 67.7% | 0.000000 | 0.000000 | 9.82 |
| `Pillar_NeuralSP_3DPhysicsOnly` | 0.6437 [0.6083, 0.6865] | 0.5268 [0.4902, 0.5712] | 0.6615 | 0.9428 | 0.1477 | 1.684 | 0.902 | 5.60% | 0.813 | 67.9% | 0.000000 | 0.000000 | 59.43 |
| `Ablation_Crystal_ASA_ColdStart` | 0.5898 [0.5640, 0.6154] | 0.5996 [0.5556, 0.6403] | 0.5944 | 0.7826 | 0.4128 | 1.633 | 0.895 | 2.05% | 0.691 | 20.1% | 0.120827 | 0.772790 | 58.35 |
| `Ablation_Crystal_ASA_Only_NoEKI` | 0.5819 [0.5376, 0.6315] | 0.6372 [0.5831, 0.6780] | 0.5941 | 0.8220 | 0.3521 | 1.663 | 0.882 | 3.19% | 0.736 | 58.1% | 0.000000 | 0.000000 | 71.41 |
| `Ablation_Crystal_ASA_WarmStart` | 0.5658 [0.5411, 0.5959] | 0.6526 [0.6079, 0.6879] | 0.5698 | 0.7578 | 0.4494 | 1.556 | 0.898 | 1.92% | 0.776 | 27.2% | 0.200430 | 0.703948 | 119.04 |
| `Crystal_Novozhilov_RegimeSP` | 0.5575 [0.5234, 0.6021] | 0.6608 [0.6103, 0.7018] | 0.5673 | 0.7882 | 0.4043 | 1.562 | 0.877 | 2.84% | 0.761 | 58.4% | 0.000000 | 0.000000 | 37.95 |
| `Crystal_SymbolicSP_Full3D_ESM2` | 0.5520 [0.5211, 0.5907] | 0.6722 [0.6367, 0.7032] | 0.5597 | 0.7712 | 0.4298 | 1.530 | 0.883 | 2.65% | 0.776 | 55.1% | 0.000000 | 0.000000 | 36.50 |
| `Ablation_NeuralSP_NoAllPairs_NoTobit` | 0.5374 [0.5063, 0.5778] | 0.7054 [0.6640, 0.7373] | 0.5467 | 0.7578 | 0.4494 | 1.396 | 0.893 | 2.52% | 0.826 | 54.0% | 0.000000 | 0.000000 | 40.73 |
| `Pillar_NeuralSP_Full3D_ESM2` | 0.5336 [0.5021, 0.5732] | 0.7094 [0.6697, 0.7408] | 0.5430 | 0.7563 | 0.4515 | 1.384 | 0.895 | 2.56% | 0.826 | 57.7% | 0.000000 | 0.000000 | 63.85 |
| `Ablation_Flat_GBDT_MutationRow` | 0.5174 [0.4927, 0.5440] | 0.7206 [0.6954, 0.7450] | 0.5194 | 0.7016 | 0.5280 | 1.536 | — | 1.61% | 0.500 | 30.9% | 0.226626 | 0.947712 | 3.10 |
| `Ablation_Flat_NeuralMLP` | 0.5094 [0.4818, 0.5410] | 0.7197 [0.6972, 0.7442] | 0.5129 | 0.7037 | 0.5253 | 1.327 | 0.894 | 1.71% | 0.795 | 38.2% | 0.173275 | 0.786714 | 7.61 |
| **`HASA_Full_v050`** | **0.5136 [0.4747, 0.5577]** | **0.7233 [0.6843, 0.7564]** | **0.5240** | **0.7468** | **0.4652** | **1.439** | **0.874** | **2.58%** | **0.812** | **60.0%** | **0.000000** | **0.000000** | **146.28** |
| `Ablation_ParallelEKI_Only_NoASA` | 0.5136 [0.4747, 0.5577] | 0.7233 [0.6843, 0.7564] | 0.5240 | 0.7468 | 0.4652 | 1.439 | 0.874 | 2.58% | 0.812 | 60.0% | 0.000000 | 0.000000 | 34.00 |

*\*MGnify model trained strictly on 34,778 leak-purged MGnify sequences (33.7 s); 0 MegaScale labels used.*

### 4.2 Absolute Stability ($\Delta G$) vs. Single-Mutation Effects ($\Delta\Delta G$)

| Endpoint | N | MAE (kcal/mol) | RMSE (kcal/mol) | R² | Spearman ρ | Notes |
|---|---:|---:|---:|---:|---:|---|
| MGnify Stability `test` (Absolute $\Delta G$) | 3,282 | 1.2555 | 1.8763 | 0.3468 | 0.6846 | Ridge (0.30) + 3-seed MLP (0.70) on ESM-2 650M mean emb + comp |
| MegaScale `test_locked` WT Absolute $\Delta G$ | 50 WTs | 1.1382 | 1.3839 | -0.9450 | 0.3314 | Severe inter-dataset absolute $\Delta G$ baseline shift |
| MegaScale `test_locked` Pooled Mutant $\Delta G$ | 47,218 | 1.1388 | 1.4298 | -0.2145 | 0.3522 | Offset dominates pooled $R^2$ |
| MegaScale `test_locked` Finite-Diff $\Delta\Delta G$ | 47,218 | 0.7303 | 1.0638 | -0.0852 | **0.5568** | Exact $\hat{G}(x_{\text{mut}})-\hat{G}(x_{\text{wt}})$ cancels offset; earns 24.6% weight in H-ASA |

### 4.3 Burial Strata (`test_locked`: Buried Core CN8 $\ge$ 8 vs. Solvent Exposed CN8 $<$ 8)

| Model | Buried Core MAE ($n=28{,}334$) | Buried Cat% | Buried ρ | Exposed MAE ($n=18{,}884$) | Exposed Cat% | Exposed ρ |
|---|---:|---:|---:|---:|---:|---:|
| `Published_ESM2_650M_ZeroShot_LLR` | 0.8063 | 7.16% | 0.3980 | 0.5545 | 1.90% | 0.3481 |
| `Pillar_NeuralSP_Full3D_ESM2` | 0.6236 | 3.66% | 0.6963 | 0.3959 | 0.92% | 0.5756 |
| `Ablation_Flat_NeuralMLP` | 0.5819 | 2.40% | 0.7315 | 0.3972 | 0.69% | 0.5737 |
| **`HASA_Full_v050`** | **0.6115** | **3.62%** | **0.7124** | **0.3815** | **1.00%** | **0.5904** |

### 4.4 Domainome 1.0 Cross-Assay Zero-Shot Transfer (535,051 Variants, 521 Human Domains, 0 Domainome Labels)

| Model | All 521 Domains ρ [95% CI] | Unseen 509 Domains ρ | Top-200 Quality ρ | SelfBias | Trypsin `KR_err` | Degron `FWYL_err` |
|---|---:|---:|---:|---:|---:|---:|
| `Published_ESM2_650M_ZeroShot_LLR` | **0.4895 [0.4777, 0.5007]** | **0.4882** | 0.5555 | 0.0000 | +0.0154 | +0.0420 |
| `EqualPrior_ESM2_plus_ProtNF_NeuralSP` | 0.4716 [0.4594, 0.4838] | 0.4691 | **0.5728** | 0.0000 | **+0.0010** | +0.1979 |
| `Naive_NeuralSP_NoNuisanceFact` | 0.4460 [0.4346, 0.4586] | 0.4428 | 0.5480 | 0.0000 | -0.0347 | +0.2076 |
| `Naive_SymbolicSP_NoNuisanceFact` | 0.4323 [0.4212, 0.4443] | 0.4297 | 0.5267 | 0.0000 | -0.0254 | +0.2102 |
| `ProteaseOnly_NF_SymbolicSP` | 0.4253 [0.4142, 0.4374] | 0.4226 | 0.5207 | 0.0000 | -0.0209 | +0.2048 |
| `NuisanceFactorized_SymbolicSP` (broad) | 0.4205 [0.4095, 0.4325] | 0.4177 | 0.5157 | 0.0000 | -0.0181 | +0.2076 |
| `HASA_NuisanceFactorized_Transfer` | 0.4202 [0.4088, 0.4326] | 0.4173 | 0.5185 | 0.0000 | -0.0170 | +0.2237 |
| `Naive_Flat_GBDT_MegaScale` | 0.4165 [0.4042, 0.4291] | 0.4126 | 0.5215 | 0.2149 | -0.0470 | +0.2402 |
| `ProteaseOnly_NF_NeuralSP` | 0.3577 [0.3457, 0.3707] | 0.3539 | 0.4629 | 0.0000 | -0.0085 | +0.3058 |
| `NuisanceFactorized_NeuralSP` (broad) | 0.3202 [0.3067, 0.3338] | 0.3160 | 0.4301 | 0.0000 | -0.0113 | +0.2921 |
| `NuisanceFactorized_DualProteaseContrast` (broad) | 0.3128 [0.3006, 0.3257] | 0.3093 | 0.4103 | 0.0000 | +0.0043 | +0.2933 |

---

## 5. Exact Discovered-Law Serialization & Orthogonal Fusion Weights

### 5.1 Champion Tier 2B Contrast-Ridge Weights (`ParallelEKI_ContrastRidge_c3`, intercept = `0.0`)

| Pillar | Raw Weight | Normalized Share | Solo `test_locked` ρ | Error Corr vs `NeuralSP_Full` | Partial r given `NeuralSP_Full` |
|---|---:|---:|---:|---:|---:|
| `NeuralSP_Full3D_ESM2` | 0.4768 | 46.4% | 0.7094 | 1.000 | — |
| `MGnify_dG_FiniteDiff` | 0.2524 | 24.6% | 0.5568 | 0.307 | +0.214 |
| `NeuralSP_3DPhysicsOnly` | 0.1381 | 13.4% | 0.5268 | 0.495 | +0.145 |
| `Crystal_SymbolicSP_Full` | 0.0845 | 8.2% | 0.6722 | 0.884 | +0.088 |
| `ESM2_650M_ZeroShot_LLR` | 0.0750 | 7.3% | 0.4454 | 0.674 | -0.123 |

- **LTV Uncertainty Calibration (`val_screen`):** `c_cal = 0.6538`.
- **Adversary Residual Whitening (`r_BB`):** Null `0.2247` → ESM-2 zero-shot `0.0849` → H-ASA Full `0.0000`.

### 5.2 Top Crystal `SymbolicStatePotential` Interaction Laws (exact antisymmetric $\Delta\Phi$)

1. `+0.42211 * d(esm2_logp)` (evolutionary state log-probability)
2. `-0.41303 * plddt_loc8 * d(mj_contact)` and `+0.40050 * plddt * d(mj_contact)` (local-vs-site structural confidence contrast modulating 3D Miyazawa–Jernigan packing)
3. `-0.29741 * plddt_loc8 * d(ss_compat)` and `+0.27758 * plddt * d(ss_compat)` (confidence-gated secondary-structure propensity compatibility)
4. `-0.29537 * d(tanh(0.5 * esm2_prob))` (saturated probability tail clamping)
5. `-0.20423 * plddt_loc8 * d(esm2_rankz)` and `+0.18883 * wcn * d(esm2_rankz)` (contact-number-weighted evolutionary constraint)

---

## 6. Structured Negative-Result & Open-Wall Registry

| Finding / Limitation | Tag | Stage of Loss | Evidence | Replacement Trigger / Likely Unlock |
|---|---|---|---|---|
| Inner `SANSession` (`2A`) adds zero point-accuracy gain over 5-pillar Parallel EKI | `DEFERRED (REPRESENTATION CEILING)` | Tier 3 consolidation (`-19.4b` Kraft MDL rejection) | `HASA_Full` = `ParallelEKI_Only` (`0.5136 MAE / 0.7233 ρ`); `r_BB = 0.000` on current 58-dim table | Introduce richer 3D atomic-graph / inverse-folding / repacking coordinates where genuine within-table higher-order epistasis (`r_BB >= 5%`) re-emerges |
| Buried-core MAE gap of symmetric state potentials vs. asymmetric `Flat_NeuralMLP` | `DEFERRED (REPRESENTATION CEILING)` | Fixed-WT-backbone AlphaFold PDB input | Core MAE `0.6115` vs `0.5819`; overall `0.5136` vs `0.5094` (while fixing SelfBias `0.173 → 0.000`, Anti `0.787 → 0.000`, StabRec `38.2% → 60.0%`) | Replace WT-only context $c_i$ with symmetric pair-relaxed context $c_i(A,B) = c_i(B,A)$ via mutant repacking (Rosetta/Boltz/AF3) |
| Hard 6-regime Novozhilov partitioning underperforms pooled `SymbolicStatePotential` | `DISPROVEN` (for dense bilinear state potentials) | `val_confirm` (`0.5461` vs `0.5301`) & `test_locked` (`0.5575` vs `0.5520`) | Hard splitting loses statistical strength across 6 regimes whereas smooth bilinear $c_i \cdot \Delta s$ already shares parameters cleanly | Reserve hard Novozhilov partitioning for genuinely discontinuous / sign-inverted regimes rather than smooth burial/SS continua |
| Broad `X_nuis` factorization collapses Domainome transfer | `DISPROVEN` (collinear nuisance spec) | MegaScale train (`g_nuis` absorbed `artifact_r2 = 29.5%`) | `surf_d_hydro` weight `-0.417` stole universal hydrophobic folding signal; Domainome ρ dropped `0.446 → 0.313` | Enforce strict orthogonality check between `X_nuis` and `X_univ` before fitting `NuisanceFactorizedModel` |
| Protease-only `X_nuis` factorization fails on Domainome cellular abundance | `DEFERRED (ASSAY-PHYSICS SIGN CLASH)` | Cross-assay transfer (`in vitro` chymotrypsin → `in vivo` yeast aPCA) | Trypsin `KR_err` fixed (`-0.047 → -0.009`), but removing negative chymotrypsin `F/W/Y/L` penalty (`-0.134`) amplified yeast hydrophobic-degron error (`FWYL_err: +0.208 → +0.306`, ρ `0.358`) | Model target-assay cellular degron / aggregation physics explicitly alongside folding $\Delta\Delta G$, rather than assuming nuisance-free $\Delta\Delta G$ equals cellular abundance |

---

## 7. Future Directions & Experimental Acquisition Roadmap (`ExperimentalDirectionHead`)

All empirical residual projections were cross-fitted strictly on `val_confirm` ($n=8{,}000$ stratified rows across 19 superfamilies; 5-fold superfamily CV; 64 permutations; $p = 0.0154$ for all four signals):
- `buried_steric_volume_clash` $\to$ `representation_ceiling (+0.194)`, `buried_core_tail_risk (+0.179)`, `within_table_epistasis (+0.161)`
- `alphafold_structural_uncertainty_1_minus_pLDDT` $\to$ `scaffold_generalization_gap (+0.623)`, `missing_3d_context (+0.623)`
- `protease_surface_nuisance_norm` $\to$ `cross_assay_transfer_gap (+0.433)`

1. **Wave 0 — Existing Public Datasets & Representations (`$4,550`, `+1.120 bits` EIG, all `estimated_cross_fitted`):**
   - `3D_InverseFolding_Embeddings_MPNN_ESMIF` (`$150`, `+0.551 bits`, `36.74 util/$10k`, 81.5% angle-break efficiency)
   - `ProThermDB_ThermoMutDB_Calorimetry` (`$700`, `+0.367 bits`, `4.59 util/$10k`, 86.8% angle-break efficiency)
   - `Mutant_Repacked_3D_Structures_Boltz_AF3` (`$3,700`, `+0.202 bits`, `0.96 util/$10k`, 87.5% angle-break efficiency)
2. **Wave 1 — Targeted Wet-Lab / Physics Acquisition (`$93,000`, `+0.798 bits` EIG, `assumed`, 25% GIGO discount; total `$100k` plan = `1.917 bits`, `2.49×` wide-over-narrow gain):**
   - `Stabilizing_Enriched_MultiAssay_DMS` (`$61,000`, `+0.423 bits`, 99.1% angle-break efficiency)
   - `Short_MD_Explicit_Water_FEP_Probe` (`$32,000`, `+0.375 bits`, 87.0% pre-Wave-0 angle efficiency)
   - **Collinear repeat to avoid:** `Repeat_More_Small_Proteolysis_Domains` (`0.0005 util/$10k`, `73,000×` lower marginal utility than 3D inverse folding).
3. **Over-the-Horizon Weitzman Pandora's Box Probes (`$25k` sequential reversible probe budget):**
   - #1 `Short_MD_Explicit_Water_FEP_Probe` ($p=0.35$, $c=\$4.5\text{k}$, $z_{\text{Weitzman}} = \$62{,}143$)
   - #2 `Double_Mutant_Thermodynamic_Cycles` ($p=0.30$, $c=\$7.0\text{k}$, $z_{\text{Weitzman}} = \$41{,}667$)
   - #3 `Mutant_Repacked_3D_Structures_Boltz_AF3` ($p=0.60$, $c=\$900$, $z_{\text{Weitzman}} = \$30{,}500$)
   - Every probe requires unwarped superfamily-disjoint confirmation before adoption.
4. **Unresolved Modeling & Theoretical Directions:**
   - Symmetric mutant-repacked context $c_i(A,B)=c_i(B,A)$; two-assay factorization separating proteolysis vs. cellular degrons; testing whether inner symbolic ASA recovers positive Kraft MDL headroom once 3D inverse-folding & repacking features lift the representation ceiling.

---

## 8. Exact Reproduction Commands

```bash
# 0. Verify all existing SAN / H-ASA tests remain 100% green
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q tests/ test_unified_self_abstractor_api.py

# 1. Strict homology-cluster-disjoint split & leakage audit (~20s)
python3 experiments/protein_stability_v050/step1_splits_and_audit.py

# 2. Extract 3D AlphaFold PDB biophysics + WT-masked ESM-2 650M features (~1.5m on 1x RTX 3060)
python3 experiments/protein_stability_v050/step2_extract_features.py

# 3. MGnify absolute dG training & zero-shot finite-diff transfer to MegaScale (~15m on 1x RTX 3060)
PYTHONPATH=experiments/protein_stability_v050:. python3 experiments/protein_stability_v050/step3_mgnify_dg_vs_ddg.py

# 4. Full H-ASA v0.5.0 pipeline, locked ablations, Kantorovich-Novozhilov & GIGO audit (~14m)
PYTHONPATH=experiments/protein_stability_v050:. OMP_NUM_THREADS=8 python3 experiments/protein_stability_v050/step4_hasa_v050_main_and_ablations.py

# 5. Domainome 1.0 zero-shot cross-assay transfer & nuisance-factorization ablations (~9m)
PYTHONPATH=experiments/protein_stability_v050:. OMP_NUM_THREADS=8 python3 experiments/protein_stability_v050/step5_domainome_transfer.py
PYTHONPATH=experiments/protein_stability_v050:. OMP_NUM_THREADS=8 python3 experiments/protein_stability_v050/step5b_protease_only_and_audit.py

# 6. ExperimentalDirectionHead cross-fitted residual projections & roadmap (~1s)
PYTHONPATH=experiments/protein_stability_v050:. python3 experiments/protein_stability_v050/step6_experimental_direction_and_audit.py

# 7. Regenerate 300-DPI figures & compile 4-page Nature-style PDF (~3s)
python3 experiments/protein_stability_v050/step7_generate_figures.py
python3 experiments/protein_stability_v050/step7_build_nature_pdf.py
```
