# Agent & Technical Verification Dossier — `self-abstracting-biomed-v10`

Paired machine-scannable companion to the 4-page human research brief [`Self_Abstracting_Biomed_V10_Report.pdf`](Self_Abstracting_Biomed_V10_Report.pdf), following `REPORT_STYLE_GUIDE.md`.

---

## 1. Provenance & Contract Header

| Field | Value |
|---|---|
| Repository | `jutaipal/self-abstracting-networks` |
| Branch | `self-abstracting-biomed-v10` (parent: `self-abstracting-biomed-v9@9d76502d`) |
| Primary Results Artifact | `benchmarks/self_abstracting_biomed_v10/results/biomed_v10_results.json` |
| Test Suite | `pytest -v benchmarks/self_abstracting_biomed_v10/test_biomed_v10.py` (`3/3` passed) |
| Global Null FD Audit | `26 / 26` regimes at `0.0000` shuffled-label False Discovery Rate |
| Hardware / Budget | NVIDIA GeForce RTX 3060 (12 GB VRAM), local Python `/opt/venv/bin/python3`, `$0.00` API |
| Seeds | 5 Murcko splits (`42..46`) for ToxCast/Wall B/D; 3 Murcko splits (`42..44`) for QM8/MUV; 3 edge/cold splits (`42..44`) for KGs; 5-fold stratified CV (`seed=42`) for TUDataset graphs |

### Data Provenance (SHA-256 Prefixes)
| File / Dataset | SHA-256 Prefix (16 hex) | Role |
|---|---|---|
| `qm8.csv.gz` | `a55e9c6e327fad20` | Scale 0 quantum excitation (`21,786` mols, `E1-CC2`, `E2-CC2`) |
| `toxcast_data.csv.gz` | `02c8b96da666884a` | EPA mechanistic toxicology (`8,597` mols × `617` assays, 6 families) |
| `muv.csv.gz` | `b47b5e92b2b76ed2` | Ultra-scale PubChem virtual screening (`93,087` deck; `43,119` active subset) |
| `biosnap_dg_assoc.tsv.gz` | `65745bf5a9b9e91e` | Human Disease–Gene (`21,357` links, `519` diseases, `7,294` genes) |
| `biosnap_chse_decagon.csv.gz` | `f8c6fa39f0c36965` | Clinical monopharmacy side effects (`174,977` links, `639` drugs) |
| `biosnap_gf_genefunc.tsv.gz` | `c71b1ef14f2a485c` | BioSNAP UniProt–GO summary (`16,628` rows; 1 protein/GO term) |
| `Mutagenicity_graph_labels.txt` | `b604c7dcbfdf8919` | Ames Salmonella genotoxicity (`4,337` graphs) |
| `NCI109_graph_labels.txt` | `8ab9932d5347b935` | Second NCI anti-cancer tumor line (`4,127` graphs) |
| `DHFR_graph_labels.txt` | `bdd65eb1813b2a68` | Dihydrofolate reductase inhibitors (`756` graphs) |
| `COX2_graph_labels.txt` | `106e76e03040eb40` | Cyclooxygenase-2 inhibitors (`467` graphs) |

---

## 2. Anti-Leakage & Integrity Assertions

| Check | Status | Verification Mechanism |
|---|---|---|
| Zero precomputed descriptors (molecular) | PASS | Strictly raw SMILES → 12 local electronic channels + 4 APSP graph distances; zero 3D geometries on QM8 |
| Scaffold disjointness (QM8, ToxCast, Wall B/D, MUV) | PASS | `balanced_scaffold_split` asserts `len(s_tr & s_cf) == len(s_tr & s_te) == len(s_cf & s_te) == 0` |
| Leave-One-Family-Out ToxCast distillation | PASS | Target family excluded from `tc_by_fam` before macro ranking |
| Cold-start KG edge deletion & matched negatives | PASS | All edges touching held-out genes/drugs deleted; entity-matched negatives lock Single-Scale AUROC to `0.5000` |
| OOF internal temperature calibration leakage check | PASS | 3-fold scaffold-stratified OOF runs strictly inside `idx_tr`; zero `val_confirm`/`test` labels touched |
| Shuffled-label Null FD across all 26 regimes | PASS | `26/26` regimes at `0.0000` FD (`test_master_v10_results_invariants`) |

---

## 3. Complete Unabridged Scoreboards

### 3.1 Scale 0 Quantum Chemistry (`QM8`, `21,786` Molecules, 3 Murcko Splits)
| Endpoint | Pure Sparse MPNN (12-ch) `R²` (`Cat%`) | V10 Quantum Crystal `R²` | V10 Quantum Hybrid `R²` (`Cat%`) | Modes (`C/R/J`) | Null FD |
|---|---:|---:|---:|---|---:|
| `QM8_E1-CC2` | `0.8444` (`1.0%`) | `0.7011` | **`0.8897` (`0.3%`)** | `0/3/0` | `0.0000` |
| `QM8_E2-CC2` | `0.7249` (`1.9%`) | `0.5986` | **`0.7708` (`1.1%`)** | `0/2/1` | `0.0000` |

### 3.2 EPA `ToxCast-617` (6 Families, LOFO) & Wall B/D (`BACE`, `BBBP`, `ClinTox`) (5 Murcko Splits)
| Endpoint | `N` | `T_oof` | Pure MPNN (OOF) | Scratch / PC ZS | Multi-Dial ZS | V10 OOF Hybrid | Modes (`C/R/J`) | Null FD |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `Tanguay_ZF_120hpf_ActivityScore` | `1,033` | `1.21` | `0.6445` | `0.5994` | **`0.7051`** | **`0.7099`** | `2/0/3` | `0.0000` |
| `APR_HepG2_CellLoss_72h_dn` | `1,033` | `1.46` | `0.7434` | `0.7349` | `0.7291` | `0.7295` | `5/0/0` | `0.0000` |
| `BSK_hDFCGF_Proliferation_down` | `1,438` | `1.24` | `0.7530` | `0.7403` | `0.7417` | **`0.7569`** | `3/0/2` | `0.0000` |
| `ATG_PXRE_CIS_up` | `3,412` | `1.49` | `0.7899` | `0.7741` | `0.7776` | `0.7883` | `3/1/1` | `0.0000` |
| `NVS_NR_hER` | `1,128` | `1.59` | `0.6356` | **`0.7011`** | `0.5399` | `0.6677` | `5/0/0` | `0.0000` |
| `TOX21_TR_LUC_GH3_Antagonist` | `7,932` | `1.14` | `0.8409` | `0.7928` | `0.8036` | `0.8280` | `1/3/1` | `0.0000` |
| `BACE` (Wall B OOF) | `1,513` | `2.25` | `0.7953` | `0.6234` | `0.6604` | `0.7406` | `3/1/1` | `0.0000` |
| `BBBP` (Wall B OOF) | `2,037` | `1.31` | `0.8307` | `0.8242` | `0.8368` | **`0.8581`** | `2/2/1` | `0.0000` |
| `ClinTox_CT_TOX` (Wall D 5-Dial) | `1,477` | `1.10` | `0.9267` | `0.5634` | `0.5634` | `0.8220` | `3/0/2` | `0.0000` |

### 3.3 Ultra-Scale PubChem `MUV-93k` (`43,119` Active-Assay Compounds, 3 Scaffold-Stratified Splits)
| Assay | `N` (`Pos`) | Pure MPNN | Scratch Crystal | 5-Dialect ZS | V10 OOF Hybrid | Modes (`C/R/J`) | Null FD |
|---|---:|---:|---:|---:|---:|---|---:|
| `MUV-548` | `14,734` (`29`) | `0.6934` | `0.5000` | `0.5000` | **`0.7954`** | `0/3/0` | `0.0000` |
| `MUV-600` | `14,728` (`30`) | `0.4714` | `0.5000` | `0.5000` | **`0.5371`** | `2/1/0` | `0.0000` |
| `MUV-644` | `14,623` (`30`) | `0.7199` | `0.5000` | `0.5000` | **`0.7233`** | `1/2/0` | `0.0000` |
| `MUV-689` | `14,601` (`29`) | `0.5305` | `0.5000` | `0.5000` | `0.5000` | `3/0/0` | `0.0000` |

### 3.4 Exact-ID Human Clinical & Genomics Knowledge Graphs (3 Seeds Each)
| Network & Regime | Single-Scale Only | + Cross-Scale Crystal | + Cross-Scale Hybrid | Δ AUROC | Null FD |
|---|---:|---:|---:|---:|---:|
| `DG-AssocMiner × Human PPI` Transductive | `0.7846` | `0.8040` | **`0.8046`** | `+0.0200` | `0.0000` |
| `DG-AssocMiner × Human PPI` Cold-Start Gene | `0.5000` | `0.6505` | **`0.6707`** | **`+0.1707`** | `0.0000` |
| `ChSe-Decagon` Transductive | `0.7469` | `0.7481` | `0.7481` | `+0.0012` | `0.0000` |
| `ChSe-Decagon` Cold-Start Drug (283-drug wall) | `0.5000` | `0.5197` | `0.5197` | `+0.0197` | `0.0000` |
| `ChG-Miner × GF-Miner` Transductive | `0.8473` | `0.8473` | **`0.8699`** | `+0.0226` | `0.0000` |
| `ChG-Miner × GF-Miner` Cold-Start Protein (1-row GO) | `0.5000` | `0.5488` | `0.5488` | `+0.0488` | `0.0000` |

### 3.5 Five Biomedical Graph Benchmarks (`O(E)` Sparse 2-Hop Motifs, 5-Fold Stratified CV)
| Dataset | `N` (`V_max`) | Bag-of-Nodes | Pure Sparse GNN | 2-Hop Crystal | V10 Hybrid | Null FD |
|---|---:|---:|---:|---:|---:|---:|
| `Mutagenicity` | `4,337` (`417`) | `0.7595` | `0.8137` | `0.7824` | **`0.8471`** | `0.0000` |
| `NCI109` | `4,127` (`111`) | `0.7119` | `0.7501` | `0.7115` (`ZS 0.7349`) | **`0.7936`** | `0.0000` |
| `DHFR` | `756` (`71`) | `0.6750` | `0.7145` | `0.6961` | **`0.7520`** | `0.0000` |
| `COX2` | `467` (`56`) | `0.6741` | `0.5652` | `0.5000` | `0.6173` | `0.0000` |
| `DD` | `1,178` (`5,748`) | `0.8284` | `0.8369` | `0.7815` | `0.8310` | `0.0000` |

---

## 4. Negative-Result & Open-Wall Registry

1. **`GF-Miner` Cold-Start Protein DTI (`0.5488`) — Tag: `DEFERRED (UPSTREAM DATA DEDUPLICATION)`:** BioSNAP `GF-Miner` has 1 protein per GO term (`0` shared GO terms). **Replacement Trigger:** Replace with full EBI `goa_human.gaf.gz` (`~18k` proteins × `~15k` shared GO terms) in `biomed-v11`.
2. **`MUV` Global Symbolic Crystal (`0.5000`) — Tag: `DEFERRED (REPRESENTATION + CONTRAST SCORING)`:** `~18` positive training graphs among `9,600` decoys rarely clear global 64-perm null thresholds. **Replacement Trigger:** Add localized 2-hop chemical-alert/pharmacophore motif primitives + positive-contrast screening.
3. **`ClinTox` 5-Dialect Zero-Shot (`0.5634`) — Tag: `DISPROVEN FOR GLOBAL AGGREGATIONS / DEFERRED FOR LOCAL MOTIFS`:** Global molecular sums/means do not transfer to idiosyncratic clinical trial failure. **Replacement Trigger:** Localized substructure-alert motif primitives distilled from `AMES`/`DILI`/`hERG`/`ToxCast`.

---

## 5. Future Directions & Acquisition Roadmap (Executing in `biomed-v11`)

- **Existing high-value datasets to ingest first (`experimentally_demonstrated` gap):** (1) Full EBI `goa_human.gaf.gz` (`11.1 MB`), (2) `QM9` (`133,885` DFT molecules), (3) `PCBA` (`437,929` PubChem BioAssay screening compounds), (4) Clinical ADMET endpoints (`hERG`, `DILI`, `AMES`, `CYP`, `Caco2`, `LD50`).
- **Modeling & uncertainty directions:** Add explicit low-parameter physical variance law $\sigma_{\text{phys}}$ (`NLL bits`, `DetAUC`, `CatRes`) and orthogonal blend evaluation against strong `Morgan-ECFP4` + `MPNN` baselines.

---

## 6. Exact Reproduction Commands
```bash
cd /home/agy/.gemini/antigravity-cli/scratch/san-biomed-v10
./benchmarks/self_abstracting_biomed_v10/replay.sh
```
