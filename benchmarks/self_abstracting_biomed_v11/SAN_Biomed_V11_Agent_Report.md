# SAN Biomedical Self-Abstraction v11 — Machine-Readable Agent Companion Dossier (`SAN_Biomed_V11_Agent_Report.md`)

Paired companion dossier to the 4-page human research brief [`Self_Abstracting_Biomed_V11_Report.pdf`](./Self_Abstracting_Biomed_V11_Report.pdf). Contains complete unabridged scoreboards, exact SHA-256 dataset provenance, anti-leakage assertions, discovered symbolic laws, negative-result registry (`DISPROVEN` / `BOUNDARY`), and exact reproduction commands.

---

## 1. Provenance, Environment & Anti-Leakage Assertions

- **Repository / Branch:** `jutaipal/self-abstracting-networks` · `self-abstracting-biomed-v11` (branched cleanly from house-style `self-abstracting-biomed-v10@aebd4af9`)
- **Date / Compute:** `2027-01-02` · Single NVIDIA GeForce RTX 3060 (12 GB VRAM, `$0.00` external API spend)
- **Cumulative Biomedical Scope (`v8 → v11`):** **43+ real published biomedical datasets** across **6 biological scales** (`15` newly ingested in `v11`: EBI `goa_human.gaf.gz`, `QM9` 133,885 DFT, `PCBA` 437,929 HTS library, and all 12 official TDC clinical ADMET panels).
- **Global Shuffled-Label Null False-Discovery Audit:** **`0 / 34` regimes (`max_fd_rate = 0.0000`)** — zero false discoveries across every dataset, scale point, cross-scale ontology join, localized motif screen, and warm-start dialect transfer.
- **Strict Anti-Leakage Assertions:**
  1. **Zero precomputed tabular descriptors or SMARTS rules:** All molecular graph inputs use exclusively the 12 raw electronic atom channels + 4 exact APSP topological channels + 48 pure graph-algebraic `LOCAL_MOTIF` operators computed on GPU from sparse `(A, W, X12, X16)`. `QM9` uses zero 3D geometries.
  2. **Strict Bemis–Murcko scaffold splits** across all molecular benchmarks (`train / val_confirm / locked test`); zero validation or test labels ever enter feature standardization, crystal selection, temperature scaling, variance-law fitting, or orthogonal blending.
  3. **Strict cold-start KG splits:** All edges incident to held-out proteins (Exp 1A) or held-out drugs (Exp 1B) are removed before graph feature extraction, with entity-matched negative sampling locking single-scale baselines to exactly `0.5000`.
  4. **Confirm-only calibration & blending:** Both the 1-scalar orthogonal blend weight (`ECFP4 + SAN`) and the 1-scalar variance recalibration factor for $\sigma_{\text{phys}}$ are fitted strictly on `val_confirm`.

### Raw Dataset SHA-256 Registry (`benchmarks/self_abstracting_biomed_v11/data/`)

| Dataset File | Biological Scale / Role | Bytes | SHA-256 (12-char) |
|---|---|---:|---|
| `goa_human.gaf.gz` | Official EBI Human Gene Ontology (`F`, `P`, `C`) | 11,094,299 | `f89605b89a86` |
| `qm9.csv.gz` | Scale 0 Quantum DFT (`133,885` molecules: `gap`, `alpha`) | 12,370,175 | `6086ef7e57f0` |
| `pcba.csv.gz` | PubChem BioAssay HTS (`437,929` molecules × `128` assays) | 15,449,358 | `b429a13ff631` |
| `tdc_admet/tdc_herg.csv` | Clinical cardiac hERG channel block (`N=655`) | 36,744 | `5f7d7d88f277` |
| `tdc_admet/tdc_dili.csv` | Drug-induced liver injury (`N=475`) | 21,562 | `e21812a9ad38` |
| `tdc_admet/tdc_ames.csv` | Ames bacterial mutagenicity (`N=7,278`) | 250,619 | `d193ade9b724` |
| `tdc_admet/tdc_cyp3a4_veith.csv` | CYP3A4 metabolic inhibition (`N=12,327`) | 613,273 | `f2b864d5969e` |
| `tdc_admet/tdc_cyp2d6_veith.csv` | CYP2D6 metabolic inhibition (`N=13,129`) | 657,778 | `2a955bad5e37` |
| `tdc_admet/tdc_cyp2c9_veith.csv` | CYP2C9 metabolic inhibition (`N=12,092`) | 609,228 | `f6830d802a6e` |
| `tdc_admet/tdc_pgp_broccatelli.csv` | P-gp drug efflux inhibition (`N=1,218`) | 65,700 | `60c2bcfaccb8` |
| `tdc_admet/tdc_bioavailability_ma.csv` | Human oral bioavailability (`N=640`) | 34,362 | `1aa2d9670aef` |
| `tdc_admet/tdc_ld50_zhu.csv` | Acute mammalian in-vivo LD50 (`N=7,385`, reg) | 270,114 | `23a8852ba9ee` |
| `tdc_admet/tdc_caco2_wang.csv` | Human intestinal Caco-2 permeability (`N=910`, reg) | 67,648 | `3d6e0385d8e9` |
| `tdc_admet/tdc_ppbr_az.csv` | Human plasma protein binding (`N=1,614`, reg) | 96,620 | `ff29356a8107` |
| `tdc_admet/tdc_half_life_obach.csv` | Human clinical half-life (`N=664`, reg, log1p) | 43,956 | `7e4768a5cd32` |

---

## 2. Experiment 1 — Shattering `v10` Wall 2 with Official EBI Human GOA & 4-Scale Clinical Polypharmacy

- **Exact UniProt Join Audit:** `2,310 / 2,324` (`99.4%`) DrugBank targets matched in `goa_human.gaf.gz`, yielding `59,809` unique protein–GO links and **`5,977` shared GO terms** (`F=1,539`, `P=3,758`, `C=680`), versus `0` shared GO terms in BioSNAP `GF-Miner`.

| Regime (3 Seeds) | Single-Scale | BioSNAP `GF` / `v9` | EBI MF Only | EBI All-3 Crystal | EBI All-3 Hybrid | Null FD |
|---|---:|---:|---:|---:|---:|---:|
| Task 1A: Transductive DTI (`15,138` edges) | `0.8555` | `0.8566` (`GF 1-row`) | `0.9237` | `0.9304` | **`0.9318`** | `0.00` |
| Task 1A: Cold-Start Unseen Protein (`0` DTI) | `0.5000` | `0.6003` (`GF 1-row`) | `0.8985` | **`0.9118`** | **`0.9118`** | `0.00` |
| Task 1B: Transductive 4-Scale DDI (`48,514`) | `0.9069` | `0.9231` (`+DTI v9`) | — | `0.9310` | **`0.9397`** | `0.00` |
| Task 1B: Cold-Start Unseen Drug DDI (`0` DDI) | `0.5000` | `0.7384` (`+DTI v9`) | — | **`0.7511`** (`0.7604` AUPRC) | **`0.7511`** | `0.00` |

- **Discovered Cold-Start Unseen-Protein Symbolic Law (`0.9118` AUROC, 5 terms):**
  `MAX(GO_ALL_TARGET_SIM)`, `LOG1P_ABS(DEG_DRUG_DTI)`, `LOG1P_ABS(DEG_GO_MF)`, `LOG1P_ABS(GO_CC_SUM)`, `MAX(GO_MF_TARGET_SIM)`.
- **Discovered 4-Scale Cold-Start Polypharmacy Symbolic Law (`0.7511` AUROC, 6 terms):**
  `ADD(CROSS_PATH_MEAN_PROT_DDI)`, `ADD(CROSS_PATH_MEAN_GO_MF_DDI)`, `LOG1P_ABS(W_CN_AA_GO_ALL)`, `ADD(CROSS_PATH_MEAN_DIS_DDI)`, `LOG1P_ABS(CROSS_PATH_SUM_PROT_DDI)`, `LOG1P_ABS(ADD(DEG_DDI_u, DEG_DDI_v))`.

---

## 3. Experiment 2 — 133,885-Molecule `QM9` Scaling, TDC Regression & Physical Heteroscedastic Uncertainty ($\sigma_{\text{phys}}$)

### 3A. 4-Order-of-Magnitude `QM9` Quantum Scaling (`133,885` DFT Mols, Locked `26,700` Unseen-Scaffold Test, 3 Seeds)

| Target & Training Scale | `Morgan_ECFP4` $R^2$ | `Pure_MPNN` $R^2$ | `Scratch_Crystal` $R^2$ | `V11_Hybrid` $R^2$ (`CatRes`) | `Orthog_Blend` $R^2$ | Null FD |
|---|---:|---:|---:|---:|---:|---:|
| `QM9_gap` ($N=500$) | `0.5920` | **`0.6517`** | `0.5459` | `0.5758` (`97.83%`) | `0.6026` | `0.00` |
| `QM9_gap` ($N=2,000$) | `0.6627` | **`0.7672`** | `0.5915` | `0.7311` (`99.24%`) | `0.7473` | `0.00` |
| `QM9_gap` ($N=8,000$) | `0.5398` | `0.5813` | `0.5928` | `0.7018` (`98.24%`) | **`0.7076`** | `0.00` |
| `QM9_gap` ($N=32,000$) | `0.7621` | `0.8942` | `0.6990` | `0.9067` (`99.82%`) | **`0.9076`** | `0.00` |
| `QM9_gap` ($N=106,211$) | `0.7998` | `0.9216` | `0.7651` | `0.9305` (`99.86%`) | **`0.9313`** | `0.00` |
| `QM9_alpha` ($N=106,211$) | `0.6478` | `0.9716` | `0.9441` | **`0.9868`** (`99.97%`, MAE `0.570` vs `0.901`) | **`0.9868`** | `0.00` |

### 3B. Clinical ADMET Regression (5 Murcko Splits) & Explicit Physical Uncertainty ($\sigma_{\text{phys}}$, 4–6 Params)

| Endpoint ($N$) | `ECFP4` $R^2$ | `MPNN` $R^2$ | `V11_Hyb` $R^2$ | `Blend` $R^2$ | $\Delta\text{NLL}$ `SAN_phys` | `DetAUC` / $\rho$ | $\Delta\text{NLL}$ Transfer (`MPNN`/`ECFP4`) | $\Delta\text{NLL}$ `Neural_MLP` | Null FD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QM9_gap` (`133,885`) | `0.7998` | `0.9216` | `0.9305` | **`0.9313`** | **`-0.0656 b`** | `0.892` / `+0.141` | `-0.0562 b` (MPNN), `-0.0202 b` (FP) | `+0.3729 b` (OOD fail) | `0.00` |
| `QM9_alpha` (`133,885`) | `0.6478` | `0.9716` | **`0.9868`** | **`0.9868`** | **`-0.1413 b`** | `0.908` / `+0.166` | `-0.1417 b` (MPNN), `+0.1244 b` (FP) | `+0.2201 b` (OOD fail) | `0.00` |
| `TDC_ld50_zhu` (`7,385`) | `0.3316` | `0.2661` | `0.3060` | **`0.3599`** | **`-0.0985 b`** | `0.707` / `+0.243` | `-0.0845 b` (ECFP4) | `-0.1949 b` | `0.00` |
| `TDC_caco2_wang` (`910`) | `0.6007` | `0.6055` | `0.5783` | **`0.6288`** | `0.0000 b` (const) | `0.500` / `0.000` | `0.0000 b` (ECFP4) | `+1.3740 b` (OOD fail) | `0.00` |
| `TDC_ppbr_az` (`1,614`) | `0.1672` | **`0.2744`** | `0.1825` | `0.2457` | **`-0.2079 b`** | `0.756` / **`+0.495`** | `-0.1556 b` (ECFP4) | `-0.0385 b` | `0.00` |
| `TDC_half_life_obach` (`664`) | **`0.1561`** | `0.0257` | `-0.0036` | `0.1477` | `-0.0043 b` | `0.489` / `0.001` | `-0.0110 b` (ECFP4) | `+1.4937 b` (OOD fail) | `0.00` |

- **Discovered $\sigma_{\text{phys}}$ Terms (Seed 42):**
  - `QM9_gap`: `Polar_frac`, `Formal_charge`, `Halogen_cnt`, `Fused_rings`, `Ring_frac` (`6` params incl. intercept).
  - `QM9_alpha`: `Aromatic_frac`, `Ring_frac`, `Formal_charge`, `Max_eccentricity`, `Fused_rings` (`6` params).

---

## 4. Experiment 3 — 8 TDC Clinical Binary ADMET Endpoints, `ClinTox`, `MUV`, and 438k-Library `PCBA` HTS

| Endpoint ($N$, pos%) | `ECFP4` AUROC | `MPNN` AUROC | `V10_Glob` Crys | `V11_Loc` Crys | `V11_Hyb` AUROC | **`Orthog_Blend`** AUROC ($\Delta$ vs FP) | `ECFP4 → Blend` AUPRC | Null FD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TDC_herg` (`655`, `68.9%`) | `0.7877` | `0.8060` | `0.8109` | `0.8109` | `0.8051` | **`0.8209` (`+0.0332`)** | `0.878 → 0.882` | `0.00` |
| `TDC_dili` (`475`, `49.7%`) | `0.8865` | `0.8237` | `0.8431` | `0.8431` | `0.8487` | **`0.8943` (`+0.0078`)** | `0.894 → 0.909` | `0.00` |
| `TDC_ames` (`7,278`, `54.6%`) | `0.8388` | `0.8032` | `0.7595` | `0.7718` (`+0.0123`, `2M`) | `0.8052` | **`0.8494` (`+0.0106`)** | `0.858 → 0.865` | `0.00` |
| `TDC_cyp3a4_veith` (`12,327`, `41.5%`) | `0.8783` | `0.8206` | `0.8047` | `0.8047` | `0.8414` | **`0.8909` (`+0.0126`)** | `0.838 → 0.850` | `0.00` |
| `TDC_cyp2d6_veith` (`13,129`, `19.1%`) | `0.8390` | `0.8042` | `0.7752` | `0.7694` | `0.8278` | **`0.8606` (`+0.0216`)** | `0.631 → 0.672` | `0.00` |
| `TDC_cyp2c9_veith` (`12,092`, `33.5%`) | `0.8660` | `0.8576` | `0.8280` | `0.8280` | `0.8620` | **`0.8870` (`+0.0210`)** | `0.749 → 0.779` | `0.00` |
| `TDC_pgp_broccatelli` (`1,218`, `53.4%`) | `0.9339` | `0.9270` | `0.8809` | `0.8809` | `0.8898` | **`0.9386` (`+0.0047`)** | `0.966 → 0.967` | `0.00` |
| `TDC_bioavailability_ma` (`640`, `76.9%`) | **`0.7340`** | `0.7069` | `0.5329` | `0.5329` | `0.5329` | `0.6599` (`-0.0741`) | `0.910 → 0.878` | `0.00` |
| `ClinTox_CT_TOX` (`1,477`) | `0.8267` | `0.8844` | `0.8068` | `0.8068` | `0.8343` | **`0.9199` (`+0.0932`)** | `0.459 → 0.607` | `0.00` |
| `MUV-548` (`14,734`, `0.20%`) | **`0.9456`** | `0.8235` | `0.5000` (`0t`) | `0.5000` (`0t`) | `0.6297` | `0.9456` (`+0.0000`) | `0.206 → 0.206` | `0.00` |
| `MUV-644` (`14,623`, `0.21%`) | **`0.8674`** | `0.6867` | `0.5000` (`0t`) | `0.5000` (`0t`) | `0.6680` | `0.8439` (`-0.0235`) | `0.115 → 0.115` | `0.00` |
| `PCBA-588342` (`54,341`, `7.79%`) | `0.8789` | `0.8390` | — | `0.8432` | **`0.8859`** | **`0.9058` (`+0.0269`)** | `0.468 → 0.572` | `0.00` |
| `PCBA-504339` (`59,060`, `4.77%`) | `0.8065` | `0.7907` | — | `0.7211` | `0.7974` | **`0.8321` (`+0.0256`)** | `0.294 → 0.335` | `0.00` |
| `PCBA-485364` (`56,921`, `3.24%`) | `0.8413` | `0.7438` | — | `0.6183` | `0.8028` | **`0.8532` (`+0.0119`)** | `0.310 → 0.323` | `0.00` |
| `PCBA-652104` (`62,586`, `1.97%`) | `0.7506` | `0.7700` | — | `0.7093` | **`0.7890`** | **`0.8050` (`+0.0544`)** | `0.086 → 0.097` | `0.00` |

- **Ames Pure-Graph `LOCAL_MOTIF` Rediscovery (`TDC_ames`, Seed 42):** `DIV_SAFE(SUM(M_POLYAROM_FUSED), N_atoms+1)` (polycyclic aromatic intercalators) + `MAX(M_HETERO_HETERO)` (N-N / N-O / O-O mutagenic bonds) + `MEAN(MUL(x2, NBR_MEAN(x4)))` -> `+0.0123` AUROC lift and `-44%` seed SD (`0.0340 → 0.0191`).

---

## 5. Experiment 4 — 44.8k In-Vitro ADMET Dialect Warm-Start Transfer (`CYP3A4+2D6+2C9+Ames → Small Clinical`)

| Small Clinical Endpoint ($N$) | Cold-Start Crystal AUROC | Warm-Dialect Crystal AUROC | $\Delta$ AUROC | Macros Adopted | Null FD | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `TDC_pgp_broccatelli` (`1,218`) | `0.8809` | **`0.9002`** | **`+0.0193`** | `2.6` | `0.00` | Positive transfer |
| `TDC_herg` (`655`) | `0.8108` | **`0.8178`** | **`+0.0070`** | `2.0` | `0.00` | Positive transfer |
| `TDC_dili` (`475`) | **`0.8431`** | `0.7827` | **`-0.0604`** | `2.4` | `0.00` | **Negative transfer** |
| `TDC_bioavailability_ma` (`640`) | `0.5330` | `0.5330` | `+0.0000` | `0.0` | `0.00` | Neutral |
| `ClinTox_CT_TOX` (`1,477`) | `0.8068` | `0.8068` | `+0.0000` | `0.4` | `0.00` | Neutral |

---

## 6. Negative-Result & Open-Boundary Registry

1. **UNCONDITIONAL WARM-START DIALECT TRANSFER (`NEGATIVE / SELECTIVE`):** Warm-starting `TDC_dili` (`N=475`) from CYP+Ames lowered Crystal AUROC by `-0.0604`. *Fix:* Compete Cold vs. Warm strictly on confirm-set NLL (`+1 bit` selection gate).
2. **ULTRA-RARE `0.20%` `MUV` PURE SYMBOLIC CRYSTAL (`BOUNDARY`):** Positive-contrast balanced-BCE screening still selected `0.0` terms on `MUV-548`/`MUV-644` (`~6` positives in `val_confirm`) at `0.0%` Null FD, while `V11_Hybrid` rose to `0.630`/`0.668` and 2048-bit `ECFP4` led at `0.946`/`0.867`.
3. **SMALL-N HUMAN PK (`BOUNDARY`):** `TDC_half_life_obach` (`N=664`, `ECFP4=0.156` vs `SAN=-0.004`) and `TDC_bioavailability_ma` (`N=640`, `ECFP4=0.734` vs `SAN=0.533`) require exact metabolic-soft-spot substructure tokens.
4. **NEURAL LOGVAR MLP UNCERTAINTY OOD (`DISPROVEN`):** Standard neural Gaussian-NLL variance heads catastrophically degraded OOD on `QM9_gap` (`+0.373 bits/mol`), `QM9_alpha` (`+0.220`), `TDC_caco2` (`+1.374`), and `TDC_half_life` (`+1.494`), confirming the structural advantage of compact 4–6 parameter $\sigma_{\text{phys}}$ laws.

---

## 7. Exact Reproduction Commands

```bash
cd benchmarks/self_abstracting_biomed_v11
bash replay.sh
# Or run pytest verification directly:
pytest -q test_biomed_v11.py
```
