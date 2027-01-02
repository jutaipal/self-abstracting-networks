# Mission — `self-abstracting-biomed-v10`

## Verbatim User Prompt
> integrate more datasets

## Scientific Objectives
Expand the Self-Abstracting Biomedical Graph Language across **11 brand-new real published biomedical datasets** (bringing the cumulative integrated biomedical corpus across `v8 -> v9 -> v10` to **28+ datasets spanning 6 biological/clinical scales — from Scale 0 Quantum Electronic Structure to Human Disease Genomics & Clinical Side Effects**), while directly testing all four open walls from `self-abstracting-biomed-v9`:
1. **Experiment 1 (`quadripartite_human_kg_v10.py`):** Exact-ID cross-scale human clinical & genomics knowledge graphs — `ChSe-Decagon` clinical monopharmacy side effects (`174,977` edges) × `ChG-TargetDecagon` (`99.6%` CID join) × `Human PPI` (`91.0%` Entrez join) × `DG-AssocMiner` human disease genes (`21,357` links, `86.4%` Entrez join to Human PPI), plus `ChG-Miner` × `GF-Miner` Gene Ontology (`54.1%` UniProt join).
2. **Experiment 2 (`quantum_toxcast_muv_v10.py`):** Brand-new Scale 0 Quantum Chemistry (`QM8`, `21,786` molecules, `E1-CC2` & `E2-CC2`), EPA Mechanistic Toxicology (`ToxCast-617`, `8,597` compounds across 6 distinct biological families including whole-organism Zebrafish 120-hpf & HepG2 hepatocytes), Wall B (`3-Fold Scaffold-Stratified OOF Calibration`), Wall D (`5-Dialect Transfer` onto `ClinTox`), and ultra-scale `MUV-93k` (`93,087`-compound PubChem virtual screening deck, `0.20%` ultra-rare actives).
3. **Experiment 3 (`oncology_genotox_motifs_v10.py`):** Four new real biomedical graph benchmarks (`Mutagenicity` 4,337 Ames genotoxicity, `NCI109` 4,127 second oncology tumor line with zero-shot `NCI1 -> NCI109` cross-tumor transfer, `DHFR` 756, `COX2` 467) plus 2-hop 3D contact-motif SGL on `DD` (`V_max = 5,748`, Wall C test).
