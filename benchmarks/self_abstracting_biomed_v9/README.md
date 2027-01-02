# Self-Abstracting Biomedical Graph Language v9 (`self-abstracting-biomed-v9`)

Scaling the Self-Abstracting Graph Language (`BiomedLangV9`) across **17+ real published biomedical datasets spanning 5 biological/clinical scales** — with **ZERO precomputed tabular descriptors**, **exact-ID cross-scale biological entity joins**, and **`0.0%` shuffled-label false discovery rate across all 24 experimental regimes (`max FD = 0.0000`)**.

Built on [`self-abstracting-biomed-v8@c5f871c0`](../self_abstracting_biomed_v8/).

---

## Key Empirical Findings

### 1. Experiment 1A — Explicit Data-Scaling Phase Transition on `41,073` Real Antiviral `HIV` Compounds (`0.0%` Null FD)
Evaluated against a **locked ~8,200-molecule unseen-scaffold test vault** (5 Bemis–Murcko seeds, `3.49%` active, zero tabular descriptors):

| Available Data (`N_avail`) | `Pure_SparseMPNN_12ch` AUROC (AUPRC) | `Scratch_Crystal_Only` | `ZeroShot_MultiDialect` | `BiomedLangV9_Hybrid` AUROC (AUPRC) | MDL Modes (`C/R/J`) | Null FD |
|---:|---:|---:|---:|---:|---|---:|
| `500` (~17 actives) | `0.5250` (`0.064`) | `0.5000` | `0.5211` | `0.5205` (`0.040`) | `5 / 0 / 0` | `0.0%` |
| `2,000` (~70 actives) | `0.6120` (`0.114`) | `0.5509` | `0.5597` | **`0.6241`** (`0.111`) | `3 / 0 / 2` | `0.0%` |
| `8,000` (~280 actives) | `0.6660` (`0.138`) | `0.5939` | `0.5901` | `0.6598` (**`0.144`**) | `1 / 2 / 2` | `0.0%` |
| `20,000` (~700 actives) | `0.6952` (`0.189`) | `0.6290` | `0.6286` | `0.6824` (**`0.194`**) | `1 / 2 / 2` | `0.0%` |
| **`32,591` (Full 41k HIV)** | `0.7053` (`0.210`) | `0.6381` | `0.6324` | **`0.7132` (`0.219`)** | **`0 / 1 / 4`** | **`0.0%`** |

### 2. Experiment 1B — Three-Dialect Vocabulary Distillation (`48` Unique Macros) & 11 Clinical/Tox/ADR Endpoints (`0/55` Null FD)
- Distilled 3 orthogonal dialects (`24` PhysChem + `24` CellTox-12 + `4` Antiviral; strict Leave-One-Assay-Out on Tox21).
- Multi-dialect zero-shot improves over PhysChem-only on `SIDER_Hepatobiliary` (`0.5727 -> 0.6150`, `+0.0423`), `Tox21_SR-p53` (`0.7544 -> 0.7782`, `+0.0238`), `BACE` (`+0.0191`), `Tox21_NR-AhR` (`+0.0090`), `Tox21_SR-ARE` (`+0.0093`), and `BBBP` (`0.8296` zero-shot > `0.8257` MPNN).
- `BiomedLangV9_Hybrid` reaches **`0.9040`** on `Tox21_SR-MMP` (beating `Pure_SparseMPNN` `0.9036` and lifting `+0.0220` over v8) and `0.8794` on `Tox21_NR-AhR` (`+0.0152` over v8).
- Honest negative boundary preserved: zero-shot `ClinTox_CT_TOX` stays at `0.5350`, and single-scale molecular `SIDER` ADRs remain capped at `0.50–0.64`.

### 3. Experiment 2 — True Exact-ID Cross-Scale Human Biomedical Knowledge Graphs (Wall 1 Resolved, `0/12` Null FD)
- **DrugBank Tripartite Polypharmacy (`48,514` DDIs × `1,203` UniProt Proteins × `5,491` MeSH Diseases, exact `DBxxxxx` join):**
  - Transductive DDI: `0.9069` (DDI-only) → `0.9231` (+DTI) → `0.9245` (+DTI+Disease Crystal) → **`0.9344`** (Hybrid, **`+0.0275`**).
  - **Inductive Cold-Start Unseen-Drug DDI (0 observed DDI edges):** `0.5000` (DDI-only) → **`0.7384`** (+DTI, **`+0.2384`**!).
- **Decagon Drug–Target (`18,690` links) × 21,868-Gene Human PPI (`338,636` physical PPIs, `91.0%` exact Entrez Gene join):**
  - Transductive DTI: `0.9724` (DTI-only) → `0.9814` (+PPI Crystal) → **`0.9875`** (+PPI Hybrid, halving remaining error!).
  - **Inductive Cold-Start Unseen-Gene Target Discovery (0 observed DTI edges):** `0.5000` (DTI-only) → **`0.8360`** (Crystal) → **`0.8786`** (Hybrid, **`+0.3786`**!).

### 4. Experiment 3 — Large 3D PDB Proteins (`DD`, `V_max = 5,748`), Oncology (`NCI1`) & Multiclass Block-MDL (`ENZYMES` Wall 2 Resolved, `0/20` Null FD)
- **`ENZYMES` (`K=6`, `n_cf=86`):** Null-Shadow-Gated Block-MDL + Internal-Screen Temperature Calibration (`T = 1.73`) lifts Hybrid AUROC from `0.6221` (v8) → **`0.7392`** (beating `Pure_SparseGNN` `0.6881` by `+0.0511` and `BagOfNodes_Linear` `0.7043` by `+0.0349`!).
- **`NCI1` (`4,110` oncology graphs):** **`0.8149`** vs `0.7899` Pure Sparse GNN (`+0.0250`) and `0.7299` Bag-of-Nodes.
- **`PROTEINS` (`1,113` PDB folds, `V_max=620`):** **`0.8215`** vs `0.8023` Pure Sparse GNN and `0.8075` Bag-of-Nodes.
- **`DD` (`1,178` large PDB proteins, `V_max=5,748`):** `O(E)` sparse GPU uses `61.5 MB` vs `148.5 GB` dense (`2,414×` memory compression); Hybrid improves to `0.8264` vs `0.8284` Bag and `0.8445` Pure Sparse GNN.

---

## Reproducibility & Artifacts
- Full replay script: `./benchmarks/self_abstracting_biomed_v9/replay.sh`
- 4-page scientific brief: [`Self_Abstracting_Biomed_V9_Report.pdf`](Self_Abstracting_Biomed_V9_Report.pdf)
- Master JSON results: [`results/biomed_v9_results.json`](results/biomed_v9_results.json)
- Open walls (5-field format): [`OPEN_WALLS.md`](OPEN_WALLS.md)
- Tests (`5/5` green): `pytest -v benchmarks/self_abstracting_biomed_v9/test_biomed_v9.py`
