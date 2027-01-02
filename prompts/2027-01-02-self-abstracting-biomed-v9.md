# Verbatim User Prompt — `self-abstracting-biomed-v9`

- **Date (UTC):** 2027-01-02
- **Branch:** `self-abstracting-biomed-v9`
- **Verified Commit:** `9d76502d57008b5e431f598441f21aaf8d1e0e2c` (`9d76502d`)
- **Parent Branch / Commit:** `self-abstracting-biomed-v8` (`c5f871c007caede9fda759cb797e49ebbe3c8897`)

## Verbatim Prompt
> OK, try to integrate larger and more diverse datasets, some solutions most likely require more data. work autonomously for 2 hours

## Summary of Delivered Artifacts
- Scaled the Self-Abstracting Biomedical Graph Language (`BiomedLangV9`) across **17+ real published biomedical datasets spanning 5 biological/clinical scales** with **0.0% shuffled-label false discovery rate across all 24 experimental regimes (`max FD = 0.0000`)** and `5/5` green `pytest` anti-leakage/equivalence tests:
  - **Experiment 1A — Explicit Data-Scaling Phase Transition on `41,073` Real Antiviral `HIV` Compounds (`scale_and_multidialect_v9.py`):** Evaluated across `N_avail ∈ {500, 2000, 8000, 20000, 32591}` against a locked ~8,200-compound unseen-scaffold test vault (5 Murcko seeds, `O(E)` `SparseMolCollection`, `2.38e-7` exact X16 match to dense v8): MDL transitions monotonically from `5/0/0` (`Crystal_Only`, zero-shot macros `0.521` vs `0.500` scratch) at `N=500` to `0/1/4` (`100%` Crystal+Fluid Hybrid) at full scale `N=32.6k`, beating 12-ch `Pure_SparseMPNN` on both AUROC (`0.7132` vs `0.7053`) and AUPRC (`0.219` vs `0.210`), `0.0%` FD at every scale.
  - **Experiment 1B — Three-Dialect Distillation (`48` unique macros: `PhysChem` + `CellTox-12` + `Antiviral`) & 11 Clinical/Tox/Organ-ADR Endpoints:** Strict Leave-One-Assay-Out on Tox21 + 4 SIDER organs (`Hepatobiliary`, `Cardiac`, `Renal`, `Vascular`) + `ClinTox` + `BBBP` + `BACE`; multi-dialect zero-shot lifts `SIDER_Hepatobiliary` (`+0.0423`), `Tox21_SR-p53` (`+0.0238`), `BACE` (`+0.0191`), `NR-AhR`, `SR-ARE`, and `BBBP` (`0.8296 > 0.8257` MPNN); TempCal+MDL Hybrid beats Pure MPNN on `Tox21_SR-MMP` (`0.9040` vs `0.9036`, `+0.0220` over v8); honest boundaries preserved on zero-shot `ClinTox` (`0.535`) and single-scale molecular `SIDER` (`0.50–0.64`).
  - **Experiment 2 — True Exact-ID Cross-Scale Human Biomedical Knowledge Graphs (`tripartite_kg_v9.py`, BiomedV8 Wall 1 Resolved):**
    - *DrugBank Tripartite (`48,514` DDIs × `1,203` UniProt targets × `5,491` MeSH diseases, exact `DBxxxxx` join):* Transductive DDI rises `0.9069 → 0.9231 (+DTI) → 0.9245 (Tripartite Crystal) → 0.9344 (Hybrid)`; Inductive Cold-Start Unseen-Drug DDI (0 DDI edges!) jumps from `0.5000 → 0.7384 (+DTI)` (`+0.2384`, `0.0%` FD).
    - *Decagon Drug–Target (`18,690` links) × 21,868-Gene Human PPI (`338,636` physical PPIs, `91.0%` exact Entrez Gene join):* Transductive DTI rises `0.9724 → 0.9814 (Crystal) → 0.9875 (Hybrid)`; Inductive Cold-Start Unseen-Gene Target Discovery (0 DTI edges!) jumps from `0.5000 → 0.8360 (Crystal) → 0.8786 (Hybrid)` (`+0.3786`, `0.0%` FD).
  - **Experiment 3 — Large 3D PDB Proteins (`DD`, `V_max=5,748`), Oncology (`NCI1`, `4,110` graphs) & `ENZYMES` (`K=6`) (`large_protein_oncology_v9.py`, BiomedV8 Wall 2 Resolved):** `O(E)` sparse GPU reduces `DD` memory `2,414×` vs `148.5 GB` dense (`0.8264` vs `0.8284` Bag, `0.8445` GNN); Null-Shadow-Gated Block-MDL + Internal Temperature Calibration (`T=1.73`) lifts `ENZYMES` to **`0.7392`** (`+0.1171` over v8, beating `0.6881` GNN and `0.7043` Bag), `NCI1` to **`0.8149`** (`+0.0250` over GNN), and `PROTEINS` to **`0.8215`** (`+0.0192` over GNN), `0/20` Null FD.
  - Strictly 4-page visually inspected `Self_Abstracting_Biomed_V9_Report.pdf` + 3 300-DPI figures + `OPEN_WALLS.md` + `README.md` + `replay.sh`.
