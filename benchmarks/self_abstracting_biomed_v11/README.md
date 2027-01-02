# Self-Abstracting Biomedical Graph Language v11 (`self_abstracting_biomed_v11`)

Integrates **15 new real published biomedical datasets** (**43+ cumulative across 6 biological scales**) into our sparse $O(E)$ Self-Abstracting Graph Language (`0/34` shuffled-label false discoveries):

1. **Experiment 1 (`exp1_full_goa_and_quadripartite_v11.py`)**: Replaces deduplicated BioSNAP `GF-Miner` with the official EBI Human Gene Ontology (`goa_human.gaf.gz`, `99.4%` UniProt match, `5,977` shared GO terms), shattering `v10` Wall 2 (`ColdStart_UnseenProt`: `0.6003 → 0.9118` AUROC pure symbolic Crystal) and lifting 4-scale clinical polypharmacy (`DDI × DTI × EBI GOA × Disease`) to `0.9397` transductive / `0.7511` cold-start.
2. **Experiment 2 (`exp2_qm9_134k_scaling_uncertainty_v11.py`)**: 4-order-of-magnitude data scaling on `133,885` `QM9` DFT molecules (`gap` `R²=0.9305`, `alpha` `R²=0.9868`, `CatRes=99.97%`) + 4 official TDC clinical ADMET regression panels + explicit 4–6 parameter physical heteroscedastic uncertainty laws ($\sigma_{\text{phys}}$) that beat Neural LogVar MLPs OOD and transfer orthogonally onto unmodified `Pure_MPNN` and `Morgan_ECFP4`.
3. **Experiment 3 (`exp3_tdc_admet_motifs_pcba_v11.py`)**: Pure graph-algebraic `LOCAL_MOTIF` primitives across all 8 official TDC clinical binary ADMET endpoints, `ClinTox`, `MUV`, and 4 `54k–63k` `PCBA` HTS assays (sampled from the `437,929`-compound PubChem BioAssay deck), showing confirm-fitted orthogonal blend wins over 2048-bit Morgan ECFP4 on **11/12** clinical and HTS screens.
4. **Experiment 4 (`exp4_dialect_transfer_v11.py`)**: 44.8k in-vitro CYP+Ames dialect warm-start transfer onto 5 small clinical endpoints (`P-gp +0.019`, `hERG +0.007`, honest negative transfer `DILI -0.060`).

## Deliverables

- Human 4-Page House-Style Research Brief: [`Self_Abstracting_Biomed_V11_Report.pdf`](./Self_Abstracting_Biomed_V11_Report.pdf)
- Machine-Readable Agent Companion Dossier: [`SAN_Biomed_V11_Agent_Report.md`](./SAN_Biomed_V11_Agent_Report.md)
- Master Consolidated JSON: [`results/biomed_v11_results.json`](./results/biomed_v11_results.json)
- Verification Suite: `pytest -q test_biomed_v11.py` (4/4 passing)
- Full Replay Script: `bash replay.sh`
