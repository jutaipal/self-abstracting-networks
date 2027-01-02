# Open Walls & Next Frontiers (`self-abstracting-biomed-v8`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation.

---

### Wall 1 — Tripartite Cross-Scale Entity Linkage (Drug SMILES → 3D Target Protein → Human PPI Pathway Network)
- **What fails:** `BiomedLangV8` unifies 10 published datasets across 4 biological scales under ONE graph-language grammar and demonstrates zero-shot macro transfer from physical chemistry to clinical toxicology/ADRs (`Tox21 SR-MMP +0.051`, `SIDER Hepatobiliary +0.022`, `BBBP 0.838`), yet Scales 1–2 (small molecules), Scale 3 (3D PDB proteins), and Scale 4 (21,538-gene Human PPI) are currently evaluated as separate benchmarks rather than joined by explicit cross-scale biological edges (`drug -> target_protein -> ppi_pathway`).
- **Where it fails:** Predicting systems-level clinical side effects (`SIDER`, `ClinTox`) and multi-target polypharmacology where drug toxicity arises from off-target binding to essential hubs inside the human PPI network.
- **Root cause:** Joining small molecules to specific human Entrez/UniProt gene IDs in BioSNAP PPI requires curated drug–target binding tables (e.g., DrugBank / BindingDB / ChEMBL) plus typed heterogeneous multi-scale message passing (`mol_graph -> target_node -> ppi_neighborhood`).
- **Plausible next test:** Integrate BioSNAP Drug–Target interactions (`ChG-Miner` / TDC `BindingDB`) directly onto our `BioSNAP Human PPI` + `SIDER`/`ClinTox` molecules, letting SGL compose molecular Crystal primitives with target-protein PPI hubness/pathway features to predict organ-system ADRs.
- **Expected payoff:** Tests whether true multi-scale mechanistic graphs (molecule × target × human interactome) lift clinical ADR prediction (`SIDER` `0.638` → `>0.75`) beyond single-scale molecular graphs.

---

### Wall 2 — Small-N Multiclass Block-MDL & Prevalence-Calibrated Binary Fluid Gating
- **What fails:** On `ENZYMES` (`N=600`, `K=6` EC classes, `n_cf=86` ≈ 14 proteins/class), greedy 1-feature-at-a-time Crystal peeling stopped at 1 feature (`AUROC = 0.6007`, `0.0%` FD), trailing dense 24-feature `BagOfSSE_Linear` (`0.7006`) and `Pure_SparseGNN` (`0.6803`). Similarly, on imbalanced binary clinical endpoints (`Tox21 SR-MMP`, `Tox21 NR-AhR`, `SIDER`), the fixed Bernoulli-MDL neural bit penalty chose `Crystal_Only` on 2–5 of 5 splits, leaving a `~0.018–0.023` AUROC gap behind `Pure_MPNN_Cls_12ch_Matched`.
- **Where it fails:** Small-N multiclass problems (`n_cf / K < 20`) where no single scalar separates all `K` classes, and imbalanced binary tasks (`pos_rate < 0.20`) where raw Bernoulli bit gains per sample are smaller than Gaussian regression bit gains.
- **Root cause:** Single-feature greedy forward selection cannot detect complementary feature blocks in multiclass classification, and the neural weight-energy penalty (`6.0 + 1.5*log2(1+w_en)`) was calibrated for Gaussian NLL rather than binary entropy scale `H(p_pos)`.
- **Plausible next test:** Scale the Fluid MDL bit penalty by target Bernoulli entropy `H(p_pos)` and introduce L1-screened block-of-`k` multiclass candidate evaluation under a single block Kraft penalty on `ENZYMES` and `Tox21`.
- **Expected payoff:** Closes the small-N multiclass wall on `ENZYMES` and lifts `Tox21`/`SIDER` hybrid AUROC above `Pure_MPNN` while keeping `0.0%` shuffled-label FD.

---

### Wall 3 — Dedicated Clinical Safety / Toxicophore Macro-Dialect Beyond Bulk Physical Chemistry
- **What fails:** Zero-shot transfer of the 27 Physical-Chemistry macros failed cleanly on `ClinTox_CT_TOX` (`AUROC = 0.5615` vs `0.8696` scratch/integrated), showing that idiosyncratic clinical trial failure is driven by specific reactive toxicophores rather than bulk solubility or logD.
- **Where it fails:** Clinical safety endpoints governed by specific chemical substructures (e.g., nitroaromatics, Michael acceptors, reactive halides, structural alerts) rather than bulk lipophilicity/polarity.
- **Root cause:** The Physical-Chemistry Macro-Dialect was distilled strictly from `ESOL`, `FreeSolv`, and `Lipophilicity`, which never reward rare reactive substructures.
- **Plausible next test:** Distill a second orthogonal **Cellular-Toxicology Macro-Dialect** strictly from `Tox21` (12 assays) and test zero-shot transfer onto `ClinTox` and `SIDER`, verifying whether dialect-scoped transfer (`PhysChem` + `CellTox` dialects) solves `ClinTox` zero-shot without bloating bulk ADME tasks.
- **Expected payoff:** Demonstrates modular multi-dialect biomedical knowledge accumulation across orthogonal biological mechanisms.
