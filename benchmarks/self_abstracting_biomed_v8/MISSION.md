# Mission Prompt & Provenance (`self-abstracting-biomed-v8`)

## Verbatim User Continuation Prompt
> OK, can you now try to integrate datasets across the broad biomedical field?

## Scope
Cross-scale biomedical integration of 10 real published datasets spanning 4 distinct biological scales under ONE unified Self-Abstracting Graph Language (`BiomedLangV8`):
1. Small-molecule physical chemistry (`ESOL`, `FreeSolv`, `Lipophilicity` — 5,968 molecules, source macro-vocabulary)
2. Clinical pharmacology, cellular toxicology & human organ ADRs (`BBBP`, `BACE`, `Tox21_SR-MMP`, `Tox21_NR-AhR`, `ClinTox_CT_TOX`, `SIDER_Hepatobiliary` — 18,676 endpoint measurements under 5 Murcko splits each)
3. Macromolecular 3D PDB protein structures (`PROTEINS` 1,113 folds, `ENZYMES` 600 6-class enzymes in `O(E)` sparse GPU IR)
4. Human systems-biology interactome (`BioSNAP Human PPI` — 21,538 genes, 338,636 physical interactions under leakage-free edge splits)
