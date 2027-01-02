# Verbatim User Prompt — `self-abstracting-biomed-v10` (House-Style Redo) & `self-abstracting-biomed-v11`

- **Date (UTC):** 2027-01-02
- **Branches & Verified Commits:**
  - `self-abstracting-biomed-v10` (House-Style Redo): `aebd4af9ecfa94be81771a8bf1d75a8b11affa42` (`aebd4af9`)
  - `self-abstracting-biomed-v11`: `8df24a0996a83c4e5df910060f447aa0c5d1fa32` (`8df24a09`)
- **Parent Branch / Commit:** `self-abstracting-biomed-v10` (`aebd4af9ecfa94be81771a8bf1d75a8b11affa42`)

## Verbatim Prompt
> sorry, this is the house style. can you please redo and then go on for 3 hours

*(Accompanied by the 4-page canonical house-style PDF reference `SAN_Protein_Stability_Report_(5).pdf`.)*

## Summary of Delivered Artifacts
- **Part 1 (`self-abstracting-biomed-v10@aebd4af9`):** Rebuilt `Self_Abstracting_Biomed_V10_Report.pdf`, all 3 Nature-style figures, and paired machine-readable `SAN_Biomed_V10_Agent_Report.md` strictly matching `REPORT_STYLE_GUIDE.md` and the canonical 4-page house style; visually inspected page-by-page.
- **Part 2 (`self-abstracting-biomed-v11@8df24a09`):** Integrated **15 new real published biomedical datasets** (**43+ cumulative across 6 biological scales**) with **`0/34` shuffled-label false discoveries (`max_fd = 0.0000`)** and `4/4` green `pytest` verification:
  - **Experiment 1 (`exp1_full_goa_and_quadripartite_v11.py`):** Official EBI Human GOA (`goa_human.gaf.gz`, `99.4%` UniProt match, `5,977` shared GO terms) shattered `v10` Wall 2: cold-start unseen-protein DTI `0.6003 (1-row GO) -> 0.9118` pure 5-term symbolic Crystal (`+0.3115`); transductive DTI `0.8555 -> 0.9318`; 4-scale polypharmacy (`DDI x DTI x EBI GOA x Disease`) lifted to `0.9397` transductive and `0.7511` cold-start unseen drug.
  - **Experiment 2 (`exp2_qm9_134k_scaling_uncertainty_v11.py`):** 4-order-of-magnitude `QM9` scaling (`133,885` DFT mols, locked `26.7k` unseen-scaffold test): `QM9_gap` `R² = 0.9305` (`CatRes = 99.86%`, vs `0.9216` MPNN, `0.7998` ECFP4), `QM9_alpha` `R² = 0.9868` (`MAE = 0.570` vs `0.901` MPNN, `CatRes = 99.97%`, 12-term Crystal alone `0.9441`). Explicit 4–6 parameter physical variance laws $\sigma_{\text{phys}}$ cut Gaussian NLL (`-0.066` to `-0.208 bits/mol`, `DetAUC = 0.89–0.91` on `QM9`, `ρ = +0.495` on `TDC_ppbr_az`) and transferred orthogonally onto unmodified `Pure_MPNN` (`-0.056` / `-0.142b`) and `Morgan_ECFP4` (`-0.085` / `-0.156b`), while a standard Neural LogVar MLP degraded OOD (`+0.373` / `+0.220b` on `QM9`).
  - **Experiment 3 (`exp3_tdc_admet_motifs_pcba_v11.py`):** Pure graph-algebraic `LOCAL_MOTIF` primitives across all 8 TDC clinical binary ADMET endpoints, `ClinTox`, `MUV`, and 4 `54k–63k` `PCBA` HTS panels (`437,929`-compound library). Rediscovered polyaromatic & hetero-hetero alerts on `TDC_ames` (`+0.0123` Crystal AUROC); confirm-fitted `Orthogonal_Blend(ECFP4 + SAN)` outperformed BOTH `Morgan_ECFP4` and `Pure_MPNN` on **11/12** clinical ADMET + PCBA screens (`ClinTox +0.093`, `PCBA-652104 +0.054`, `hERG +0.033`, `PCBA-588342 +0.027` with AUPRC `0.468 -> 0.572`). Honest boundaries preserved on `0.20%` `MUV` Crystal (`0` terms) and small-N PK (`Half-Life`, `Bioavailability`).
  - **Experiment 4 (`exp4_dialect_transfer_v11.py`):** 44.8k in-vitro CYP+Ames dialect warm-start transfer lifted `TDC_pgp` (`+0.0193`) and `TDC_herg` (`+0.0070`) while honestly documenting negative transfer on small-N `TDC_dili` (`-0.0604`).
  - Visually verified 4-page house-style `Self_Abstracting_Biomed_V11_Report.pdf` + 3 300-DPI figures + paired `SAN_Biomed_V11_Agent_Report.md` + `README.md`, `MISSION.md`, `OPEN_WALLS.md`, `replay.sh`.
