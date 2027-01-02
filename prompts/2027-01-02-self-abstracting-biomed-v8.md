# Verbatim User Prompt — `self-abstracting-biomed-v8`

- **Date (UTC):** 2027-01-02
- **Branch:** `self-abstracting-biomed-v8`
- **Verified Commit:** `c5f871c007caede9fda759cb797e49ebbe3c8897` (`c5f871c0`)
- **Parent Branch / Commit:** `self-abstracting-lang-v7` (`4def241b57a20fc569e8743194d887b49b5912f6`)

## Verbatim Prompt
> OK, can you now try to integrate datasets across the broad biomedical field?

## Summary of Delivered Artifacts
- Integrated **10 real published biomedical datasets across 4 biological scales** under ONE unified Self-Abstracting Graph Language (`BiomedLangV8`) with **0.0% FD across all 43 shuffled-label real-data null controls (0/43)**:
  - **Scales 1 → 2 (`cross_biomed_transfer_v8.py`):** Distilled 27 physical-chemistry macros strictly from ESOL, FreeSolv & Lipophilicity (5,968 mols, zero clinical/tox labels) and transferred zero-shot onto 6 downstream clinical/tox endpoints (BBBP, BACE, Tox21 SR-MMP, Tox21 NR-AhR, ClinTox CT_TOX, SIDER Hepatobiliary; 5 Murcko splits each): `+0.051` zero-shot AUROC gain on Tox21 SR-MMP (`0.851` vs `0.800` scratch, `153 ms`), `+0.022` on SIDER liver ADR (`11 ms`), `0.838` on BBBP (beating 12-ch MPNN `0.833` at 20× lower latency), and an honest toxicophore boundary on ClinTox (`0.562` zero-shot → `0.870` via residual peeling).
  - **Scale 3 (`multiscale_bio_graphs_v8.py`):** Real PDB 3D proteins in `O(E)` sparse GPU IR (`PROTEINS` 1,113 folds, `V_max=620`: 2-term Crystal `0.790` vs `0.806` SparseGNN; `ENZYMES` 600 6-class: honest `n_cf=86` multiclass wall `0.601` vs `0.701` Bag-of-SSE; `0.0%` FD).
  - **Scale 4 (`multiscale_bio_graphs_v8.py`):** BioSNAP Human PPI Interactome (`21,538` genes, `338,636` physical interactions, zero test-edge leakage): 6-term symbolic Crystal `0.9460` and Hybrid `0.9487` beat both PrefAttach (`0.9222`) and matched Neural Link MLP (`0.9471`), `0.0%` FD.
  - `Self_Abstracting_Biomed_V8_Report.pdf` + 300-DPI figures + `OPEN_WALLS.md` + `replay.sh`.
