# Open Walls & Next Frontiers (`self-abstracting-biomed-v9`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation.
*(Note: BiomedV8 Wall 1 [Tripartite Cross-Scale Entity Linkage] and Wall 2 [ENZYMES K=6 Multiclass & Tox21 SR-MMP Calibration] were resolved in `self-abstracting-biomed-v9`.)*

---

### Wall A — End-to-End SMILES-to-Interactome Joining for Clinical SIDER Organ-System ADRs
- **What fails:** Single-scale 2D molecular graphs across all four SIDER organ systems (`Hepatobiliary`, `Cardiac`, `Renal`, `Vascular`; `N = 1,391`) plateau at `0.500–0.644` AUROC even with 3-dialect transfer and temperature-calibrated MPNNs, whereas Experiment 2 proved that joining exact biological entity IDs across DrugBank/Decagon/Human-PPI unlocks `+0.238` to `+0.379` AUROC in cold-start pharmacology.
- **Where it fails:** Systems-level human organ adverse drug reactions (`SIDER`) whose mechanism depends on off-target binding to specific human proteins and downstream PPI pathways rather than 2D chemical structure alone.
- **Root cause:** SIDER CSV entries contain raw SMILES strings without direct DrugBank/PubChem/Entrez target links; bridging SMILES -> canonical InChIKey -> DrugBank/STITCH CID -> Decagon/ChG-Miner targets -> Human PPI was outside the current local offline tables.
- **Plausible next test:** Map SIDER & ClinTox canonical InChIKeys to DrugBank/STITCH IDs using an offline PubChem/ChEMBL identifier table and compose SGL molecular Crystal primitives with Drug–Target + 21,868-gene Human PPI pathway features end-to-end.
- **Expected payoff:** Directly tests whether end-to-end molecule × target × human-interactome graphs lift human clinical organ-ADR AUROC from `~0.60` toward `>0.75`.

---

### Wall B — Adaptive Internal Calibration Split Regime (`Stratified` vs `Scaffold-Disjoint` Screen Split)
- **What fails:** In Experiment 1, fitting internal temperature `T_hat` on a *scaffold-disjoint* 15% screen split strongly lifted balanced/moderately-imbalanced `BACE` (`0.7810` vs `0.7164` MPNN) and `BBBP` (`0.8570` vs `0.8165` MPNN), whereas on extremely imbalanced rare-scaffold screens (`HIV` `3.5%` pos, `ClinTox` `7.5%` pos), holding out an entire scaffold cluster for internal early-stopping starved training of rare active scaffolds (where a *stratified* internal split lifted `HIV N=FULL` to `0.7132` vs `0.7053` MPNN and `Tox21_SR-MMP` to `0.9040` vs `0.9036` MPNN, while leaving `BACE` conservative at `0.6602`).
- **Where it fails:** Switching cleanly between rare-positive (`pos < 10%`) and balanced (`pos ~ 50%`) out-of-distribution scaffold splits without a single fixed internal split heuristic.
- **Root cause:** Stratified internal validation under-estimates unseen-scaffold overconfidence on balanced datasets, while single-fold scaffold-disjoint internal validation has high variance when total positives are scarce (`<100` active compounds).
- **Plausible next test:** Replace the single internal 85/15 split with 3-fold out-of-fold (OOF) scaffold-stratified calibration strictly inside `idx_tr` (balancing positive counts across scaffold folds) so EVERY dataset gets low-variance unseen-scaffold temperature estimates without starving training of rare active scaffolds.
- **Expected payoff:** Unifies the `BACE 0.781 / BBBP 0.857` calibration gains with the `HIV 0.713 / Tox21 0.904` rare-active gains under one clean OOF calibration rule.

---

### Wall C — High-Cardinality 3D Residue Graphs (`DD`, `82` Node Labels, `V_max = 5,748`)
- **What fails:** On `DD` (`1,178` large PDB 3D proteins, `1.69M` contact edges), `BiomedLangV9_TempCal_Hybrid` rose from `0.8097` → `0.8264` (matching `BagOfNodes_Linear` `0.8284`) yet still trailed `Pure_SparseGNN_Matched` (`0.8445`) by `0.0181` AUROC.
- **Where it fails:** Large 3D macromolecular graphs with very high discrete node-type cardinality (`82` chemical/residue types) and dense long-range contact graphs where 2-layer learned embeddings compress 82-way local structural motifs more compactly than a handful of scalar symbolic summaries.
- **Root cause:** Our `DD` candidate grammar projected 82 raw node labels into top-24 + 1 rare bucket and built pairwise interactions only over the top 6 labels, leaving mid-frequency residue-pair contact motifs (`C_alpha` spatial motifs across 82 types) unexpressed in Crystal.
- **Plausible next test:** Add unsupervised spectral/SVD residue-type embeddings or 2-hop residue-motif counts (e.g., `K-mer` 3D contact triangles) as native sparse SGL primitives on `DD` and test on larger protein-function benchmarks (e.g., `PDBbind` / `AlphaFold` contact graphs).
- **Expected payoff:** Tests whether compact symbolic 3D contact-motif primitives let Crystal+Fluid overtake pure GNNs on `V > 5,000` macromolecular structures.

---

### Wall D — Zero-Shot Idiosyncratic Clinical Toxicophores (`ClinTox_CT_TOX`)
- **What fails:** Expanding zero-shot transfer from `24` PhysChem macros (`0.5634`) to `48` Three-Dialect macros (`PhysChem + CellTox-12 + Antiviral`, `0.5350`) still failed to transfer zero-shot onto FDA clinical trial failure (`ClinTox_CT_TOX`), even though full target-specific peeling + Hybrid recovered `0.815–0.909`.
- **Where it fails:** Rare idiosyncratic clinical safety failures (`7.5%` positive rate) driven by reactive functional groups, organometallic/heavy-atom alerts, and specific off-target liabilities absent from bulk PhysChem and in-vitro Tox21 screens.
- **Root cause:** Global whole-molecule graph aggregations (`SUM`/`MEAN`) distilled from solubility, logD, and general stress pathways do not encode localized rare substructure alerts (e.g., nitroaromatics, Michael acceptors, reactive halides, metal chelates).
- **Plausible next test:** Distill a localized **Substructure-Alert / ToxCast-617 Dialect** (8,576 compounds × 617 mechanistic assays) with explicit `MAX(LOCAL_MOTIF)` primitives and evaluate zero-shot transfer onto `ClinTox_CT_TOX`.
- **Expected payoff:** Directly tests whether localized mechanistic assay breadth (`ToxCast-617`) solves zero-shot clinical trial safety prediction.
