# Cross-Biomedicine Self-Abstracting Graph Language (`self-abstracting-biomed-v8`)

Built on `self-abstracting-lang-v7@4def241b`, `self-abstracting-biomed-v8` integrates **10 real published biomedical datasets spanning 4 distinct biological scales** (~26,350 molecular and 3D protein graphs + 338,636 human protein–protein interactions) under ONE unified Self-Abstracting Graph Language with strict anti-leakage controls and **`0.0%` false discoveries across all 43 shuffled-label real-data null runs (`0/43`)**:

### Experiment A (Scales 1 → 2): Zero-Shot Physical-Chemistry Macro Transfer Across Clinical Pharmacology, Toxicology & Human Organ ADRs
- **Stage 1:** Distills **27 symbolic graph macros** strictly from physical chemistry (`ESOL`, `FreeSolv`, `Lipophilicity` — 5,968 molecules, zero clinical/tox labels) in `10.1s` on RTX 3060 GPU.
- **Stage 2 (5 balanced Bemis–Murcko scaffold splits each, ZERO tabular descriptors, `0/30` Null FD):**
  - **`Tox21_SR-MMP`** (5,789 compounds, mitochondrial toxicity): Zero-shot 27 PhysChem macros achieve **`AUROC 0.8511` (`153 ms`) vs `0.8001` scratch (`+0.0510` positive zero-shot transfer!)**; Integrated Hybrid reaches `0.8820` (vs `0.8998` MPNN).
  - **`SIDER_Hepatobiliary`** (1,363 drugs, human clinical liver ADR): Zero-shot macros achieve **`0.6236` (`11 ms`) vs `0.6019` scratch (`+0.0217` positive transfer!)**; Integrated Hybrid `0.6378` (vs `0.6614` MPNN).
  - **`BBBP`** (2,034 drugs, CNS barrier): Zero-shot macros achieve **`0.8383` (`50 ms`)**, beating 12-ch Pure MPNN (`0.8332`, `~1,000 ms`) at 20× lower latency; Scratch Crystal `0.8427`.
  - **`BACE`** (1,512 compounds, Alzheimer's protease): Integrated Hybrid **`0.7636`** beats 12-ch Pure MPNN (`0.7536`).
  - **`Tox21_NR-AhR`** (6,524 compounds): Zero-shot macros **`0.8494` (`105 ms`)** match full scratch (`0.8518`); Integrated Hybrid `0.8642` (vs `0.8846` MPNN).
  - **`ClinTox_CT_TOX`** (1,454 drugs, FDA trial failure — **honest negative transfer boundary**): Zero-shot PhysChem macros drop to `0.5615` (toxicophores ≠ bulk logD/solubility), while target-specific residual peeling immediately recovers **`0.8696`** (vs `0.8724` MPNN).

### Experiment B (Scales 3 & 4): Real 3D PDB Protein Folds & the 21,538-Gene Human PPI Interactome
- **Scale 3 — Real PDB 3D Proteins (`O(E)` Sparse GPU IR, 5-Fold Stratified CV, `0/10` Null FD):**
  - `PROTEINS` (1,113 PDB folds, `V_max = 620`): 2-term symbolic Crystal reaches **`AUROC 0.7900`** (vs `0.7955` Bag-of-SSE, `0.8057` Sparse GNN).
  - `ENZYMES` (600 6-class EC enzymes, `n_cf = 86` — **honest small-N multiclass wall**): 1-term Crystal reaches `0.6007` (vs `0.7006` Bag-of-SSE, `0.6803` Sparse GNN, `0.0%` FD).
- **Scale 4 — BioSNAP Human PPI Interactome (`21,538` human genes, `338,636` physical interactions, 3 leakage-free edge splits, `0/3` Null FD):**
  - `PrefAttach`: `0.9222` | `Pure_LinkMLP`: `0.9471` | **`BiomedLangV8_PPI_Crystal_Only` (6-term closed-form law)**: **`0.9460`** | **`BiomedLangV8_PPI_Hybrid`**: **`0.9487`** (beats all baselines!).

## Quick Replay
```bash
bash benchmarks/self_abstracting_biomed_v8/replay.sh
```
