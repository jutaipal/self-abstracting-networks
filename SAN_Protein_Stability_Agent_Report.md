# SAN Mission 1 & Mission 2 — Agent & Technical Verification Report

> **Audience:** Autonomous AI agents, automated verifiers, and engineering/scientific reviewers.  
> **Paired Human Research Brief (4-page *Nature*/*Science* style for protein biophysicists + general scientific readers):** [`SAN_Protein_Stability_Report.pdf`](SAN_Protein_Stability_Report.pdf)  
> **Reporting Standard:** [`REPORT_STYLE_GUIDE.md`](REPORT_STYLE_GUIDE.md) · [`AGENTS.md`](AGENTS.md)

---

## 1. Machine-Scannable Provenance & Contract Header

```yaml
repository: jutaipal/self-abstracting-networks
branch: unified-self-abstractor-api
main_branch_modified: false
commits:
  mission1_repair: "92777f1"
  mission2_benchmark: "e97a011"
  prompts_branch_log: "48e032a"
hardware:
  gpu: "NVIDIA GeForce RTX 3060 (12 GB VRAM)"
  python: "/opt/venv/bin/python3 (PyTorch 2.8.0+cu128)"
  threads: "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4"
determinism:
  seed: 2026
  paid_api_spend_usd: 0.0
  mission2_wall_seconds: 714.33
test_suite:
  command: "pytest -q tests/ inference_self_abstraction/test_itsa.py test_unified_self_abstractor_api.py"
  status: "52 passed, 0 failed"
data_sha256_prefix16:
  megascale_train0: "d12e8a865e52fc9a"
  megascale_val0: "2fb0c40731275cc1"
  megascale_test0: "143813ce81bfefb7"
  fig3_published_preds: "b98c1acf5ae6a7e5"
  mgnify_dmsv4_splits: "f0e146fab1e2fd32"
  domainome_table2: "d51e28772201eb05"
raw_results_json:
  mission1: "results/mission1_permutation_and_integrity_audit.json"
  mission2: "results/mission2_protein_stability_results.json"
novelty_or_breakthrough_claims: false
```

---

## 2. Code & API Contract Deltas (Mission 1 + Mission 2)

| File | Delta | Backward Compatibility |
|---|---|---|
| `san/session/engine.py` | Replaced all column-index prefixes (`[:14]`, `[:8]`, `[:7]`) with `_select_equivariant_coord_subset()` + `_screen_interactions_equivariant()` (vectorized all-pairs BLAS for `d <= 96`, exact conditioned 2nd-moment parity matrices $\Delta H^{(k)}_{ij} = N^{-1}\sum_n r_n s_{ni} s_{nj} s_{nk}$ across all $\binom{d}{3}$ triples for `d <= 80`, deterministic 20k stride screening for `N > 20k`); isolated `val_confirm` completely from `inspect()` & advisers (top-1 screened candidate confirmed via Law-2 Telescoping Kraft); fixed `CompositeAdviser` spend & `AWAITING_HUMAN` billing; enforced strictly monotonic `cumulative_candidates_tested`, `budget.*`, `adviser_budget.*`, and `_kraft_eval_step` across `rollback()`; added optional `val_groups`, `feature_names`, `initial_features`, `pair_corr_floor`, `enable_hinge_pairs`, and declarative `pos_part_prod` / `neg_part_prod`. | **100% preserved** (all new kwargs default to `None`/`False`; existing default API & JSON schema unchanged). |
| `san/advisers/protocol.py` | Added `"pos_part_prod"` and `"neg_part_prod"` to `VALID_FEATURE_KINDS` and arity-2 check in `validate_advice_safety()`. | **100% preserved.** |
| `san/advisers/builtin.py` | Canonicalized symmetric indices (`sorted`) and score-merged `top_residual_pairs` + `top_residual_triples` in `AlgorithmicAdviser` (prevents pair starvation of `xor3` at `d = 64`); tracked exact `calls_consumed` inside `CompositeAdviser`. | **100% preserved.** |
| `adversarial_self_abstractor/protein_dms/zero_shot_stability_asa.py` | New zero-shot stability module: `extract_pdb_structure_features()` (28 AlphaFold 3D+biophysical descriptors, zero DSSP dependency), `featurize_megascale_rows()`, `HeteroscedasticStabilityNet` (`f_BB` & `r_BB`), `MGnifyAbsoluteStabilityCNN`, `BiophysicalStabilityAdviser` (`r_BB`-prioritized `san.advisers.Adviser`), and `evaluate_per_protein_stability()`. | Additive module. |
| `tests/test_san_session_and_advisers.py` | Added regression tests for exact column-permutation equivariance (`max_drift < 1e-10`), `val_confirm` isolation, monotonic rollback accounting, `CompositeAdviser` budget cap, `val_groups` group-disjoint splitting, and `pos_part_prod`/`neg_part_prod` discovery + JSON round-trip. | `52/52` green. |

---

## 3. Scientific Integrity, Leakage & Null-Control Assertions

| Check | Result | Target / Gate | Status |
|---|---|---|---|
| Mission 1 column permutation drift (5 seeds × 5 perms × 5 active arms) | **`0.000000`** (`R² = 0.9888`) | `< 1e-10` | **PASS** |
| Mission 1 high-$d$ tail zero-marginal recovery (`d = 24 / 48 / 64`, signal in last 5 cols) | **`R² = 0.9884 / 0.9871 / 0.9876`** (`xor3=True`, `271 ms` at `d=64`) | `> 0.95` | **PASS** |
| Mission 1 pure-null FWER (`20` seeds, `d = 16`, `AlgorithmicAdviser`) | **`0 / 20 (0.0%)`** | `<= 5%` | **PASS** |
| Mission 1 code-injection safety filter (`exec`/`eval`/`lambda`/`__import__`) | **`100%` blocked** | `100%` | **PASS** |
| MegaScale PDB residue alignment across all 298 WT proteins | **`298 / 298 (100.0%)`** exact | `100%` | **PASS** |
| MegaScale `fig3` ground-truth identity (`experiment == ddG_ML`) | `max abs diff = 2.38e-7` (`r = 1.000000`, `28,172/28,172`) | `< 1e-5` | **PASS** |
| MegaScale cluster & homology exclusion (test = 28 proteins, 17 clusters) | Excluded `17` test clusters (`75` prots) + `3` seq-id clusters (`15, 47, 135`); **verified max global seq-id = `26.61%`** (`Bio.Align.PairwiseAligner`) | `<= 30.0%` & disjoint clusters | **PASS** |
| `SANSession` internal `val_groups` split (`34` val proteins, `24` clusters) | `16` screen clusters ∩ `8` confirm clusters `= ∅` | Strictly disjoint | **PASS** |
| Domainome 1.0 homology exclusion vs. MegaScale train+val | Excluded `12` domains `> 30%`; kept `138` domains (`48` Pfam families, `174,752` variants); **verified max global seq-id = `29.7%`** | `<= 30.0%` & 0 Domainome labels | **PASS** |

---

## 4. Unabridged Quantitative Scoreboards

### 4.1 Experiment A — MegaScale Zero-Shot $\Delta\Delta G$ (`28` Unseen Proteins, `28,172` Single Substitutions)

- Split: Train = `166` proteins (`73` clusters, `149,138` mutants), Val = `34` proteins (`24` clusters, `30,844` mutants), Test = `28` proteins (`17` clusters, `28,172` mutants). Feature scaling: zero-preserving positive RMS scaling fit strictly on train (`0.0` preserved for signed deltas & burial counts).

| Model | Prot MAE (mean / med) | Prot $\rho$ | All MAE | All $r$ | Cat `>2` | `q99` | Cov90 | NLL (b) | Unc $\rho$ | Core MAE | Surf MAE | Params | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_Mean` | 0.814 / 0.822 | 0.000 | 0.820 | 0.000 | 6.1% | 3.16 | 90.1% | 2.14 | 0.000 | — | — | 2 | 0.00 |
| `MGnify_AbsDG_FiniteDiff` | 0.851 / 0.877 | 0.314 | 0.861 | 0.307 | 11.5% | 3.86 | 88.8% | 2.34 | 0.000 | 1.264 | 0.520 | 123,289 | — |
| `H0_SeqOnly_Linear` | 0.700 / 0.680 | 0.492 | 0.708 | 0.480 | 3.8% | 2.85 | 90.8% | 1.94 | 0.000 | 0.863 | 0.645 | 19 | 0.17 |
| `H1_Linear_3D` | 0.620 / 0.603 | 0.616 | 0.626 | 0.634 | 2.4% | 2.50 | 91.5% | 1.70 | +0.258 | 0.787 | 0.483 | 29 | 0.04 |
| `SAN_Autonomous_ASA` | 0.606 / 0.604 | 0.618 | 0.610 | 0.652 | 2.2% | 2.40 | 91.4% | 1.66 | +0.282 | 0.773 | 0.439 | 39 | 23.3 |
| **`SAN_PureBiophys_ASA`** | **0.600 / 0.601** | **0.625** | **0.604** | **0.661** | **2.1%** | **2.38** | **91.6%** | **1.65** | **+0.282** | **0.768** | **0.433** | **40** | **39.3** |
| `f_BB_NoASA` (3-seed MLP) | 0.587 / 0.593 | 0.659 | 0.591 | 0.674 | 2.1% | 2.33 | 94.6% | 1.77 | -0.012 | 0.764 | 0.430 | 227,718 | 38.2 |
| `SAN_ASA_Guided_NN` | 0.592 / 0.601 | 0.659 | 0.596 | 0.679 | 1.9% | 2.31 | 95.1% | 1.78 | -0.194 | 0.749 | 0.446 | 240,809 | 78.2 |
| `SAN_ASA_Plus_MGnify` | 0.587 / 0.582 | 0.661 | 0.591 | 0.677 | 2.0% | 2.34 | 95.6% | 1.78 | -0.056 | 0.748 | 0.432 | 364,831 | 78.2 |
| `Published_ProteinDPO` | 0.693 / 0.662 | 0.754 | 0.702 | 0.675 | 8.1% | 3.71 | 89.0% | 2.14 | — | 1.092 | 0.369 | — | — |
| `Published_Single_SaProtdG` | 0.507 / — | 0.784 | 0.513 | 0.719 | 3.0% | — | 89.8% | 1.65 | — | — | — | — | — |
| `Published_SaProtdG` | 0.503 / 0.440 | 0.795 | 0.510 | 0.726 | 2.7% | 2.53 | 89.7% | 1.62 | — | 0.714 | 0.316 | — | — |
| `Published_ThermoMPNN` | 0.529 / 0.505 | 0.765 | 0.535 | 0.754 | 1.5% | 2.16 | 89.7% | 1.57 | — | 0.695 | 0.385 | — | — |
| `Published_Single_ESM3dG` | 0.499 / — | 0.770 | 0.507 | 0.743 | 2.1% | — | 89.4% | 1.59 | — | — | — | — | — |
| `Published_ESM3dG` | 0.489 / 0.417 | 0.775 | 0.497 | 0.755 | 2.0% | 2.32 | 89.4% | 1.56 | — | 0.679 | 0.318 | — | — |

#### 3-Fold Cluster-Disjoint Internal Cross-Validation (`200` Non-Test MegaScale Proteins)

| Fold (`n_prots`) | `H1_Linear_3D` MAE / $\rho$ | `SAN_PureBiophys_ASA` MAE / $\rho$ | `f_BB_NoASA` MAE / $\rho$ | `SAN_ASA_Guided_NN` MAE / $\rho$ |
|---|---:|---:|---:|---:|
| Fold 0 (`77`) | 0.588 / 0.579 | **0.573 / 0.594** | 0.546 / 0.644 | 0.551 / 0.642 |
| Fold 1 (`49`) | 0.599 / 0.529 | **0.579 / 0.554** | 0.549 / 0.605 | 0.552 / 0.616 |
| Fold 2 (`74`) | 0.577 / 0.574 | **0.552 / 0.598** | 0.543 / 0.638 | 0.540 / 0.643 |
| **Mean (3 folds)** | **0.588 / 0.561** | **0.568 / 0.582** | **0.546 / 0.629** | **0.548 / 0.634** |

#### Adversarial Residual Critic (`r_BB`) Whitening & Exact Discovered Nonlinear Laws

- **`r_BB` BEFORE ASA (`H1_Linear_3D` residuals):** test residual var = `0.66789`, `r_BB` extractable $R^2$ = **`7.18%`** (`0.04799 kcal²/mol²`).
- **`r_BB` AFTER ASA (`SAN_PureBiophys_ASA` residuals):** test residual var = `0.62774`, `r_BB` extractable $R^2$ = **`3.05%`** (`0.01917 kcal²/mol²`) → **`60.05%` of `r_BB`-extractable nonlinear variance absorbed into 6 explicit terms**:

| Rank | `kind` | Expression (RMS-scaled physical zero preserved) | Weight (kcal/mol) | Origin | Struct Bits |
|---:|---|---|---:|---|---:|
| 1 | `pair_prod` | `d_polarity * cn_8A` | `-0.3894` | `adviser:composite_adviser` | 8.0 |
| 2 | `pair_prod` | `hse_up * plddt` | `-0.2609` | `autonomous` | 8.0 |
| 3 | `pair_prod` | `d_polarity * hse_up` | `-0.1222` | `adviser:composite_adviser` | 8.0 |
| 4 | `xor2` | `xor2(d_aromatic, plddt)` | `-0.0611` | `autonomous` | 8.0 |
| 5 | `pair_prod` | `d_charge * neigh_charge` | `-0.0479` | `autonomous` | 8.0 |
| 6 | `pair_prod` | `d_sheet_prop * neigh_hydropathy` | `+0.0445` | `autonomous` | 8.0 |

---

### 4.2 Experiment B — MGnify Stability Absolute $\Delta G$ (`451,221` Train / `817` Val / `3,282` Test)

| Model | Test MAE (kcal/mol) | Pearson $r$ | Spearman $\rho$ | Cat `>2 kcal/mol` | Params |
|---|---:|---:|---:|---:|---:|
| `SeqComp_Linear_AbsDG` | 1.143 | 0.479 | 0.518 | 16.0% | 26 |
| `SAN_AbsDG_ASA` (`0` nonlinear rules accepted) | 1.143 | 0.479 | 0.518 | 16.0% | 26 |
| `MGnify_AbsDG_CNN` (1D dilated CNN, 48s GPU) | **1.063** | 0.567 | 0.586 | 13.9% | 123,289 |
| `Published_IFUM` | 1.135 | 0.598 | 0.620 | 18.3% | — |
| `Published_BioEMU` | 0.971 | 0.646 | 0.653 | 10.0% | — |
| `Published_Single_ESM3dG` | 0.605 | 0.858 | 0.873 | 3.0% | — |
| `Published_ESM3dG` | 0.595 | 0.860 | 0.874 | 2.6% | — |
| `Published_SaProtdG` | 0.615 | 0.865 | 0.878 | 2.4% | — |

### 4.3 Experiment C — Domainome 1.0 Auxiliary Cellular Abundance (`aPCA`, `138` Unseen Domains, `48` Pfam Families, `174,752` Variants, Zero Domainome Training Labels)

| Model (Sequence-Only Zero-Shot Transfer) | Per-Domain $\rho$ (mean) | Per-Domain $\rho$ (median) | Per-Pfam $\rho$ (mean) | Pooled $\rho$ |
|---|---:|---:|---:|---:|
| `MGnify_AbsDG_FiniteDiff` | 0.106 | 0.103 | 0.117 | 0.094 |
| `SAN_Seq_ASA_Guided_NN` (MegaScale) | 0.243 | 0.243 | 0.239 | 0.216 |
| `f_BB_SeqOnly_NoASA` (MegaScale) | 0.250 | 0.260 | 0.242 | 0.241 |
| `H0_SeqOnly_Linear` (MegaScale) | 0.278 | 0.283 | 0.274 | 0.270 |
| **`SAN_Seq_ASA` (MegaScale)** | **0.285** | **0.292** | **0.280** | **0.258** |
| `BLOSUM62_Only` (0-param evolutionary ceiling) | 0.299 | 0.298 | 0.296 | 0.288 |

---

## 5. Structured Negative-Result & Open-Wall Registry (Per `AGENTS.md`)

| ID | Finding / Wall | Status | Stage of Loss | Evidence | Replacement Trigger / Likely Unlock |
|---|---|---|---|---|---|
| `W1` | Adding SAN backbone to 228k MLP (`SAN_ASA_Guided_NN`) does not beat `f_BB_NoASA` on mean per-protein MAE (`0.592` vs `0.587`; CV `0.548` vs `0.546`) | **DISPROVEN** (for smooth 28-feature tabular MLP) | Surface variance (`0.430 -> 0.446`) offsets buried-core gain (`0.764 -> 0.749`) | Both held-out `fig3` test & 3-fold CV | Only reconsider residual MLP fusion when SAN discovers non-smooth/higher-order primitives unavailable to MLP, or when regularizing residual head strictly by burial stratum. |
| `W2` | `0.06–0.11 kcal/mol` MAE and `0.10–0.14` $\rho$ gap vs. `ThermoMPNN` (`0.529`), `SaProtdG` (`0.503`), `ESM3dG` (`0.489`) | **DEFERRED (REPRESENTATION CEILING)** | Missing atomic/evolutionary inputs (only `3.05%` residual left in `r_BB` on 28 coarse PDB features) | `r_BB` whitening (`7.18% -> 3.05%`) + core MAE (`0.75` vs `0.68`) | **Unlock:** Supply atomic rotamer clash/H-bond/SASA energies (e.g., FoldX/Rosetta-lite or GNN geometric messages) and/or frozen PLM log-odds (`ESM2`/`ProteinMPNN`) as declarative SAN inputs, then re-run `SANSession` + `r_BB` whitening. |
| `W3` | Neural Gaussian-NLL variance heads invert OOD uncertainty ranking (`uncRho = -0.012` to `-0.194`) | **DISPROVEN** (unregularized neural log-var OOD) | Neural `head_logvar` overfits training-protein heteroscedasticity | Reliability deciles (`Fig 2b`) & NLL (`1.77–1.78b` vs `1.65b` physical law) | **Unlock:** Replace neural `head_logvar` with an explicit SAN-discovered physical variance law (or cluster-grouped post-hoc calibration). |
| `W4` | MGnify absolute-$\Delta G$ 1D-CNN finite differences fail on single-mutant $\Delta\Delta G$ (`MAE = 0.851`, `cat>2 = 11.5%`); SAN finds `0` global AA-composition pairs for absolute $\Delta G$ | **DISPROVEN** (naive finite-diff $\Delta G$ & bag-of-AA absolute $\Delta G$) | Single-site sequence noise amplification without 3D packing; sequence-order motifs invisible to AA fractions | Exp B (`1.063` abs $\Delta G$) vs Exp A (`0.851` finite-diff $\Delta\Delta G$) | **Unlock:** Train joint multi-task ($\Delta G + \Delta\Delta G$) or structure-conditioned models rather than finite-differencing sequence-only $\Delta G$ CNNs. |
| `W5` | Sequence-only MegaScale models trail 0-param `BLOSUM62` (`0.285` vs `0.299`) on Domainome `aPCA` | **DEFERRED (MISSING 3D STRUCTURES)** | No AlphaFold PDB coordinates extracted for Domainome 138 domains in this pilot | Exp C (`138` domains, `48` Pfams) | **Unlock:** Fetch AlphaFoldDB PDBs for Domainome UniProt IDs (`uniprot_ID` already in Table 2) and evaluate `SAN_PureBiophys_ASA` (3D) zero-shot on Domainome `aPCA`. |
| `W6` | Mission 1 exact 2-way/3-way screening cuts over to equivariant coordinate pool above `d > 96` / `d > 80` | **DEFERRED (COMPUTE BOUND)** | $O(d^3)$ exact parity cost at very large $d$ | `san/session/engine.py` `_select_equivariant_coord_subset()` | **Unlock:** Randomized Walsh–Hadamard / sketching parity screens if future benchmarks require `d > 100` zero-marginal 3-way interactions. |

---

## 6. Exact Deterministic Reproduction Commands

```bash
cd /home/agy/.gemini/antigravity-cli/scratch/san-unified-api
# 1. Full unit & regression test suite (52 tests)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q tests/ inference_self_abstraction/test_itsa.py test_unified_self_abstractor_api.py
# 2. Mission 1 permutation-equivariance, tail-distractor, null-FWER & rollback audit
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_mission1_audit.py
# 3. Mission 2 full GPU benchmark (MegaScale + 3-fold CV + MGnify + Domainome)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_mission2_protein_stability.py
# 4. Regenerate airy 2-panel Nature-style figures + 4-page Human PDF Research Brief
python3 experiments/generate_mission2_figures.py
python3 experiments/build_mission2_pdf_report.py
```
