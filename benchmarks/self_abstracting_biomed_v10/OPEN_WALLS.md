# Open Walls & Next Frontiers (`self-abstracting-biomed-v10`)

Every unresolved wall below is documented in standard 5-field format for independent evaluation.
*(Resolved/Substantially Advanced in `v10`: Wall B via 3-Fold Scaffold-Stratified OOF Calibration [BBBP `0.8581`, BACE `0.7406`]; Wall C on `DD` via 2-hop motifs [`0.8310`, beating Bag-of-Nodes and within `0.0059` of Pure GNN]; plus 11 new published biomedical datasets integrated at `0.0%` Null FD across all 26 regimes.)*

---

### Wall 1 — Ultra-Rare Virtual Screening Hit Rates (`MUV-600`, `MUV-689`, `0.20%` Active Rate)
- **What fails:** While `O(E)` sparse GPU SGL scales effortlessly to the 93,087-compound PubChem MUV deck (`43,119` active-assay compounds loaded and evaluated in `35.0s`) and `BiomedLangV10_OOF_Hybrid` beats `Pure_SparseMPNN` on `MUV-548` (`0.7954` vs `0.6934`, `+0.102`), `MUV-600` (`0.5371` vs `0.4714`), and `MUV-644` (`0.7233` vs `0.7199`), symbolic Crystal alone selects `0` terms (`0.5000`) on all 4 targets and `MUV-689` stays at `0.5000` (`0.0%` Null FD).
- **Where it fails:** Extreme-imbalance (`~0.20%` active, `~18` training actives among `9,600` decoy-matched negatives) medicinal-chemistry virtual screening assays designed specifically to defeat bulk physicochemical descriptors.
- **Root cause:** With only `~18` positive training graphs across `~9,600` compounds, linear whole-molecule score correlations rarely exceed the 98th percentile of a 64-permutation null shadow over `1,064` global expressions.
- **Plausible next test:** Introduce class-weighted / positive-unlabeled (PU) contrast scoring and localized 3-hop pharmacophore-subgraph (`ECFP`/`Morgan`-analogous sparse hash or motif) primitives gated by stratified-positive permutation shadows.
- **Expected payoff:** Tests whether localized pharmacophore primitives unlock symbolic Crystal discovery at `<0.5%` virtual-screening hit rates without breaking `0.0%` Null FD.

---

### Wall 2 — Database Coverage & Sparsity in Cold-Start Clinical Side Effects (`ChSe-Decagon`, `283` Drugs) and Deduplicated Gene Ontology (`GF-Miner`)
- **What fails:** Exact-ID cross-scale joins yielded a strong cold-start unlock on dense Human Disease–Gene × Human PPI (`0.5000 → 0.6707`, `86.4%` Entrez join across `7,294` genes), yet cold-start clinical side-effect prediction on `ChSe-Decagon` reached only `0.5197` (strictly side-effect-matched negatives) and cold-start unseen-protein DTI on `GF-Miner` reached only `0.5488`.
- **Where it fails:** Cross-scale cold-start transfer when the linking bridge table has low entity count (`283` drugs shared between `ChSe-Decagon` and `ChG-TargetDecagon`) or deduplicated 1-to-1 ontology rows (`GF-Miner` contains exactly 1 protein per GO term, leaving `0` shared GO terms between any two proteins).
- **Root cause:** Upstream BioSNAP dataset sparsity/deduplication rather than a failure of the cross-scale meta-path operators themselves (as verified by the `+0.171` to `+0.379` cold-start unlocks on denser `DG-AssocMiner × PPI`, `Decagon × PPI`, and `DrugBank DDI × DTI`).
- **Plausible next test:** Ingest full multi-annotation GOA (`goa_human.gaf`, ~18,000 proteins × ~15,000 shared GO terms) and multi-thousand-drug ChEMBL/BindingDB/SIDER-PubChem CID target tables, combining 2D molecular Crystal embeddings with Drug–Target–PPI propagation.
- **Expected payoff:** Removes upstream table sparsity so cold-start clinical side effects and cold-start protein targeting receive the same dense cross-scale signal that unlocked `+0.171` to `+0.379` AUROC in genomics/interactome benchmarks.

---

### Wall 3 — Zero-Shot Idiosyncratic Clinical Trial Failure (`ClinTox_CT_TOX`)
- **What fails:** Expanding zero-shot vocabulary transfer to 5 orthogonal dialects (`PhysChem + Quantum QM8 + EPA ToxCast-Mech`, `50+` unique macros) lifted `BBBP` (`0.8242 → 0.8368`), `BACE` (`0.6234 → 0.6604`), and whole-organism Zebrafish `Tanguay` (`0.5994 → 0.7051`), yet zero-shot `ClinTox_CT_TOX` stayed at `0.5634` (while target-specific peeling + OOF Hybrid reached `0.8220`).
- **Where it fails:** Rare idiosyncratic FDA clinical trial failures driven by reactive structural alerts, heavy-metal/organometallic centers, and localized functional groups absent from bulk continuous aggregations.
- **Root cause:** Global whole-molecule aggregations (`SUM`/`MEAN`) cannot cleanly isolate rare localized toxicophores shared across only a few dozen clinical failures.
- **Plausible next test:** Add explicit local structural-alert motif primitives (`MAX` over 2-hop labeled subgraph motifs / reactive bond patterns) distilled across `Mutagenicity` (4,337 Ames genotoxicants) + `ToxCast-617` + `ClinTox`.
- **Expected payoff:** Tests whether localized genotoxicity/reactive-group motifs finally break the zero-shot `ClinTox` wall.
