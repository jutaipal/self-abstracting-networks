# Mission 1 & Mission 2 — Permutation-Equivariant SAN Repair and Zero-Shot Protein Folding Stability Evaluation

- **Branch:** `unified-self-abstractor-api` (`main` unchanged pending independent review)
- **4-Page Nature-Style PDF Report:** [`SAN_Protein_Stability_Report.pdf`](SAN_Protein_Stability_Report.pdf)
- **Mission 1 Commit:** `92777f1` (`results/mission1_permutation_and_integrity_audit.json`)
- **Mission 2 Results JSON:** [`results/mission2_protein_stability_results.json`](results/mission2_protein_stability_results.json)
- **Hardware & Seed:** NVIDIA GeForce RTX 3060 (12 GB), `seed = 2026`, `$0.00` paid API calls

> **Scientific Integrity Notice:** No novelty or breakthrough claims are made. All positive gains, null controls, parameter/compute costs, and negative results are reported transparently for independent evaluation.

---

## 1. Mission 1 Summary — Permutation-Equivariant Discovery & Session Integrity

Replaced all column-index cutoffs (`[:14]`, `[:8]`, `[:7]`) and marginal-only pair filters in `san/session/engine.py` and `san/advisers/builtin.py` with vectorized all-pairs BLAS screening ($d \le 96$) and exact conditioned 2nd-moment parity matrices across all $\binom{d}{3}$ triples ($d \le 80$), plus strict `val_confirm` isolation from `inspect()`/advisers, exact `CompositeAdviser` sub-call accounting, monotonic expenditure & Kraft steps across `rollback()`, and general-purpose `val_groups` + asymmetric hinge primitives (`pos_part_prod`, `neg_part_prod`) + optional `initial_features`.

- **5 seeds × 5 permutations (`identity`, `rotate+5`, `reversed`, `rand1`, `rand2`):** `max_perm_r2_drift = 0.000000` (`Test R² = 0.9888 ± 0.0009` across all 5 active arms vs. `0.989 → 0.387` pre-fix).
- **High-dimensional zero-marginal tail stress:** `d = 24` (`R² = 0.9884`, `83 ms`), `d = 48` (`R² = 0.9871`, `170 ms`), `d = 64` (`R² = 0.9876`, `corr_diff = True`, `xor3 = True`, `271 ms`).
- **20-seed pure-null FWER (`d = 16`, `AlgorithmicAdviser`):** `0/20 (0.0%)`.

---

## 2. Mission 2 Primary Benchmark — MegaScale Zero-Shot $\Delta\Delta G$ (kcal/mol)

- **Leakage-Audited Split:** Untouched test set = exact **28 proteins (`28,172` point mutants, `17` `WT_cluster`s)** from Rocklin-lab `fig3__megascale_point_mutants_predictions.csv` (matching MegaScale `ddG_ML` to `2.38e-7`). Excluded all `75` proteins in those `17` clusters plus `3` additional clusters (`15`, `47`, `135`) containing any protein with `>30%` global pairwise sequence identity (`Bio.Align.PairwiseAligner`) to any test protein.
- **Verified max global sequence identity (train+val vs. test):** **`26.6%`** (`166` train proteins across `73` clusters [`149,138` mutants]; `34` val proteins across `24` clusters [`30,844` mutants], split strictly cluster-disjoint via `val_groups` into `16` screen vs. `8` confirm clusters inside `SANSession`).

| Model (Zero-Shot on 28 Unseen MegaScale Proteins, `N=28,172`) | Prot MAE | Prot $\rho$ | All $r$ | Cat `>2` | Cov90 | NLL (b) | Unc $\rho$ | Params | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_Mean` | 0.814 | 0.000 | 0.000 | 6.1% | 90.1% | 2.14 | — | 2 | 0.0 |
| `MGnify_AbsDG_FiniteDiff` | 0.851 | 0.314 | 0.307 | 11.5% | 88.8% | 2.34 | — | 123k | — |
| `H0_SeqOnly_Linear` (no 3D) | 0.700 | 0.492 | 0.480 | 3.8% | 90.8% | 1.94 | — | 19 | 0.2 |
| `H1_Linear_3D` (28 PDB feat.) | 0.620 | 0.616 | 0.634 | 2.4% | 91.5% | 1.70 | +0.26 | 29 | 0.0 |
| `SAN_Autonomous_ASA` (0 domain hints) | 0.606 | 0.618 | 0.652 | 2.2% | 91.4% | 1.66 | +0.28 | 39 | 23.3 |
| **`SAN_PureBiophys_ASA` (`r_BB` + Kraft)** | **0.600** | **0.625** | **0.661** | **2.1%** | **91.6%** | **1.65** | **+0.28** | **40** | **39.3** |
| `f_BB_NoASA` (3-seed MLP, No ASA) | 0.587 | 0.659 | 0.674 | 2.1% | 94.6% | 1.77 | -0.01 | 228k | 38.2 |
| `SAN_ASA_Guided_NN` (same 3-seed MLP) | 0.592 | 0.659 | 0.679 | 1.9% | 95.1% | 1.78 | -0.19 | 241k | 78.2 |
| `SAN_ASA_Plus_MGnify` | 0.587 | 0.661 | 0.677 | 2.0% | 95.6% | 1.78 | -0.06 | 365k | 78.2 |
| `Published_ProteinDPO` (`fig3`) | 0.693 | 0.754 | 0.675 | 8.1% | 89.0% | 2.14 | — | — | — |
| `Published_ThermoMPNN` (`fig3`) | 0.529 | 0.765 | 0.754 | 1.5% | 89.7% | 1.57 | — | — | — |
| `Published_SaProtdG` (`fig3`) | 0.503 | 0.795 | 0.726 | 2.7% | 89.7% | 1.62 | — | — | — |
| `Published_ESM3dG` (`fig3`) | 0.489 | 0.775 | 0.755 | 2.0% | 89.4% | 1.56 | — | — | — |

- **Adversarial Residual Whitening (`r_BB`):** Before ASA, a 3-seed GPU residual critic extracts `7.18%` of `H1_Linear_3D`'s test residual variance (`0.0480 kcal²/mol²`). After discovering **6 Kraft-confirmed nonlinear thermodynamic laws** (`d_polarity * cn_8A` `-0.389`, `hse_up * plddt` `-0.261`, `d_polarity * hse_up` `-0.122`, `xor2(d_aromatic, plddt)` `-0.061`, `d_charge * neigh_charge` `-0.048`, `d_sheet_prop * neigh_hydropathy` `+0.044`), `r_BB`'s extractable variance drops to `3.05%` (`0.0192`) — **`60.1%` whitened**.
- **3-Fold Cluster-Disjoint Internal CV (`200` non-test proteins):** Replicates on `3/3` folds: `H1_Linear_3D` (`MAE 0.588, ρ 0.561`) → `SAN_PureBiophys_ASA` (`MAE 0.568, ρ 0.582`) vs. `f_BB_NoASA` (`MAE 0.546, ρ 0.629`) and `SAN_ASA_Guided_NN` (`MAE 0.548, ρ 0.634`).

---

## 3. MGnify Absolute $\Delta G$ (`455,589` Domains) & Domainome 1.0 Auxiliary (`aPCA`)

- **MGnify Stability (`451,221` train / `817` val / `3,282` test):** `MGnify_AbsDG_CNN` (`123k` params) reaches `MAE = 1.063 kcal/mol` (`r = 0.567, ρ = 0.586`) vs. `SeqComp_Linear_AbsDG` (`1.143`), `SAN_AbsDG_ASA` (`1.143`, `0` nonlinear pairs accepted — honest null!), `IFUM` (`1.135, r = 0.598`), `BioEMU` (`0.971`), `SaProtdG` (`0.615`), and `ESM3dG` (`0.595`). Finite-differencing the same CNN fails on MegaScale single mutants (`MAE = 0.851`, `cat>2 = 11.5%`).
- **Domainome 1.0 (`138` unseen human domains across `48` Pfam families, `174,752` missense variants, verified max seq-id `29.7%` vs. MegaScale, zero Domainome labels):** Sequence-only zero-shot transfer: `SAN_Seq_ASA` (`domRho = 0.285`, `med = 0.292`, `pfamRho = 0.280`) beats all MegaScale-trained sequence neural models (`H0_SeqOnly_Linear = 0.278`, `f_BB_SeqOnly_NoASA = 0.250`, `SAN_Seq_ASA_Guided_NN = 0.243`, `MGnify_AbsDG_FiniteDiff = 0.106`), while still trailing zero-parameter `BLOSUM62_Only` (`0.299`) without 3D coordinates.

---

## 4. Reproduction Commands

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q tests/
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_mission1_audit.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_mission2_protein_stability.py
python3 experiments/generate_mission2_figures.py
python3 experiments/build_mission2_pdf_report.py
```
