# Self-Abstracting Biomedical Graph Language v10 (`self-abstracting-biomed-v10`)

Integrates **11 brand-new real published biomedical datasets** (expanding the cumulative `v8 -> v9 -> v10` biomedical corpus to **28+ datasets across 6 biological/clinical scales** — from **Scale 0 Quantum Electronic Structure** to **Human Disease Genomics & Clinical Side Effects**) with **`0.0%` shuffled-label false discovery rate across all 26 experimental regimes (`max FD = 0.0000`)**.

Built on [`self-abstracting-biomed-v9@9d76502d`](../self_abstracting_biomed_v9/).

---

## Key Empirical Highlights

### 1. Brand-New Scale 0 — Quantum Electronic Structure (`QM8`, `21,786` molecules, zero 3D coords, `0%` FD)
- **`QM8_E1-CC2`:** `BiomedLangV10_Quantum_Hybrid` achieves **`R² = 0.8897` (`Cat = 0.3%`)** vs `0.8444` (`Cat = 1.0%`) for 12-ch `Pure_SparseMPNN` (**`+0.0453` R²**, cutting catastrophic errors by `70%`!).
- **`QM8_E2-CC2`:** **`R² = 0.7708` (`Cat = 1.1%`)** vs `0.7249` (`Cat = 1.9%`) for `Pure_SparseMPNN` (**`+0.0459` R²**).

### 2. EPA Mechanistic Toxicology (`ToxCast-617`, `6` Biological Families), Wall B (`3-Fold OOF`) & Ultra-Scale `MUV-93k` (`0%` FD)
- **Whole-Organism Zebrafish 120-hpf DevTox (`Tanguay_ZF_120hpf`):** `ZeroShot_LOFO = 0.7051` (`+0.1057` over scratch `0.5994`) and **`V10_OOF_Hybrid = 0.7099`** vs `0.6445` Pure MPNN (`+0.0654`).
- **Primary Human Fibroblast (`BSK_hDFCGF`):** **`0.7569`** vs `0.7530` MPNN; **Human ER Binding (`NVS_NR_hER`):** **`0.6677`** (`Scratch 0.7011`) vs `0.6356` MPNN.
- **Wall B Resolved via 3-Fold Scaffold-Stratified OOF Calibration:** Lifts **`BBBP` to `0.8581`** (`+0.0274` over `0.8307` MPNN; `+0.0316` over v9) and **`BACE` to `0.7406`** (`+0.0804` over v9's `0.6602`, `T_oof = 2.25`).
- **Ultra-Scale PubChem `MUV-93k` (`43,119` active-assay compounds, `1.05M` atoms, `2.28M` bonds, `0.20%` rare actives):** `BiomedLangV10_OOF_Hybrid` beats `Pure_SparseMPNN` on 3 of 4 protein targets (`MUV-548`: **`0.7954`** vs `0.6934` MPNN [`+0.1020`!]; `MUV-600`: **`0.5371`** vs `0.4714`; `MUV-644`: **`0.7233`** vs `0.7199`; mean `0.6390` vs `0.6038`), `0.0%` Null FD.

### 3. Three New Exact-ID Human Clinical & Genomics Knowledge Graphs (`0/18` Null FD)
- **Human Disease–Gene Causality (`DG-AssocMiner`, `21,357` links, `519` diseases, `7,294` genes) × 21,868-Gene Human PPI (`86.4%` exact Entrez join) × Decagon Drug Targets (`44.0%` join):**
  - Transductive causality: `0.7846` → **`0.8040`** (Crystal) / **`0.8046`** (Hybrid, `+0.0200`).
  - **Inductive Cold-Start Unseen-Gene Disease Causality (0 known disease links!):** `0.5000` → **`0.6505`** (Crystal) / **`0.6707`** (Hybrid, **`+0.1707`**!).
- **DrugBank DTI × Gene Ontology (`GF-Miner`, `54.1%` UniProt join):** Transductive DTI rises `0.8473 → 0.8699` (`+0.0226`); cold-start audit (`0.5488`) exposes BioSNAP `GF-Miner`'s 1-row-per-GO-term deduplication.
- **Clinical Side Effects (`ChSe-Decagon`, `174,977` links) × Targets × Human PPI:** Transductive `0.7469 → 0.7481`; cold-start unseen drug under strict SE-matched negatives (`0.5197`) documents the 283-drug target-coverage wall.

### 4. Four New Real Biomedical Graph Benchmarks & 2-Hop 3D Protein Motifs (`0/25` Null FD)
- **`Mutagenicity` (`4,337` Ames genotoxicity graphs):** **`0.8471`** vs `0.8137` Pure Sparse GNN (`+0.0334`) and `0.7595` Bag-of-Nodes.
- **`NCI109` (`4,127` second tumor cell line):** **`0.7936`** vs `0.7501` Pure Sparse GNN (`+0.0435`), with **`+0.0234` positive zero-shot cross-tumor macro transfer (`NCI1 → NCI109`: `0.7349` vs `0.7115` scratch!)**.
- **`DHFR` (`756`):** **`0.7520`** vs `0.7145` Pure Sparse GNN (`+0.0375`).
- **`COX2` (`467`):** **`0.6173`** vs `0.5652` Pure Sparse GNN (`+0.0521`, honest small-N vs `0.6741` Bag).
- **`DD` (`1,178`, `V_max = 5,748`, Wall C 2-hop motifs):** Rises to **`0.8310`** (beating `BagOfNodes_Linear` `0.8284` and closing the gap to `Pure_SparseGNN` `0.8369` to `0.0059`).

---

## Reproducibility & Artifacts
- Replay script: `./benchmarks/self_abstracting_biomed_v10/replay.sh`
- 4-page scientific brief: [`Self_Abstracting_Biomed_V10_Report.pdf`](Self_Abstracting_Biomed_V10_Report.pdf)
- Master JSON: [`results/biomed_v10_results.json`](results/biomed_v10_results.json)
- Open walls: [`OPEN_WALLS.md`](OPEN_WALLS.md)
- Tests: `pytest -v benchmarks/self_abstracting_biomed_v10/test_biomed_v10.py`
