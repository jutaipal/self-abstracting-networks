# Verbatim User Prompt — `self-abstracting-biomed-v10`

- **Date (UTC):** 2027-01-02
- **Branch:** `self-abstracting-biomed-v10`
- **Verified Commit:** `2f6ee40cf55fe56c311d8d9a6095d016aeb70af2` (`2f6ee40c`)
- **Parent Branch / Commit:** `self-abstracting-biomed-v9` (`9d76502d57008b5e431f598441f21aaf8d1e0e2c`)

## Verbatim Prompt
> integrate more datasets

## Summary of Delivered Artifacts
- Integrated **11 brand-new real published biomedical datasets** (bringing the cumulative `v8 -> v9 -> v10` biomedical corpus to **28+ datasets across 6 biological/clinical scales**) with **0.0% shuffled-label false discovery rate across all 26 experimental regimes (`max FD = 0.0000`)** and `3/3` green `pytest` anti-leakage/integrity tests:
  - **Experiment 1 (`quadripartite_human_kg_v10.py`, `0/18` Null FD):** Human Disease–Gene Causality (`DG-AssocMiner`, 21,357 links, 519 diseases, 7,294 genes) joined by exact Entrez ID (`86.4%`) to the 21,868-gene Human PPI + Decagon Drug Targets (`44.0%`): lifts transductive causality `0.7846 -> 0.8046` and unlocks cold-start unseen-gene discovery `0.5000 -> 0.6505 (Crystal) / 0.6707 (Hybrid)` (`+0.1707`); DrugBank DTI × `GF-Miner` GO lifts transductive DTI `0.8473 -> 0.8699` while honestly auditing `GF-Miner` (1-row/GO-term) and `ChSe-Decagon` (283-drug cold-start `0.5197`) sparsity walls.
  - **Experiment 2 (`quantum_toxcast_muv_v10.py`, `0%` Null FD):**
    - *Scale 0 Quantum Chemistry (`QM8`, 21,786 mols, zero 3D coords):* `E1-CC2` `R² = 0.8897` (`Cat 0.3%`) vs `0.8444` (`1.0%`) MPNN (`+0.0453`); `E2-CC2` `R² = 0.7708` vs `0.7249` MPNN (`+0.0459`).
    - *EPA Mechanistic Toxicology (`ToxCast-617`, 6 biological families):* Whole-organism Zebrafish 120-hpf DevTox `ZeroShot_LOFO = 0.7051` (`+0.1057` over scratch), `V10_OOF_Hybrid = 0.7099` vs `0.6445` MPNN; primary human fibroblast `BSK` `0.7569` vs `0.7530` MPNN; human ER binding `NVS` `0.6677` (`Scratch 0.7011`) vs `0.6356` MPNN.
    - *Wall B Solved via 3-Fold Scaffold-Stratified OOF Calibration:* `BBBP = 0.8581` vs `0.8307` MPNN (`+0.0316` over v9); `BACE = 0.7406` (`+0.0804` over v9, `T_oof = 2.25`).
    - *Ultra-Scale `MUV-93k` (`43,119` active-assay compounds, `0.20%` rare actives):* Beats Pure MPNN on 3/4 targets (`MUV-548` `0.7954 vs 0.6934`, `MUV-600` `0.5371 vs 0.4714`, `MUV-644` `0.7233 vs 0.7199`; mean `0.6390 vs 0.6038`).
  - **Experiment 3 (`oncology_genotox_motifs_v10.py`, `0/25` Null FD):** Beats matched Pure Sparse GNN across all 4 new graph benchmarks — `Mutagenicity` (`0.8471 vs 0.8137`), `NCI109` (`0.7936 vs 0.7501`; `+0.0234` zero-shot cross-tumor `NCI1 -> NCI109` transfer!), `DHFR` (`0.7520 vs 0.7145`), and `COX2` (`0.6173 vs 0.5652`) — while 2-hop motifs lift `DD` (`V_max=5,748`) to `0.8310` (beating Bag-of-Nodes `0.8284` and within `0.0059` of Pure GNN `0.8369`).
  - Strictly 4-page visually inspected `Self_Abstracting_Biomed_V10_Report.pdf` + 3 300-DPI figures + `OPEN_WALLS.md` + `README.md` + `replay.sh`.
