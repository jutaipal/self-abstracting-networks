# Feature-first yeast promoter pilot (2026-12-16)

User supplied HighQuality.pTpA.Glu.test.txt.gz from de-Boer-Lab/CRM2.0, the published high-quality random-promoter pTpA glucose test set (9982 rows). This is a new internally split pilot, NOT an external evaluation against the published model. Keep 9900 rows with intact scaffold prefix TGCATTTTTTTCACATC and suffix GGTTACGGCTGTT, remove both; retain variable-length inserts. Three overlapping repeated splits: 4455 discovery, 2970 confirmation, 2475 test; reverse complement groups kept together. Data not redistributed. Source: https://github.com/de-Boer-Lab/CRM2.0/blob/master/example/HighQuality.pTpA.Glu.test.txt.gz. No independent perturbation/assay data.

## Detector and comparisons

Enumerate strand-canonical k-mer counts. Composition baseline uses length and A/C/G/T counts, ridge alpha1 on discovery; compute residual from only this baseline. No subtraction of any motif. For k=5,6,7 compute marginal count-effect slopes and approximate standardized scores on original composition-adjusted measurements. Require discovery total count >=7, confirmation >=4, abs discovery score >=2.8, signed confirmation >=1.2. One-substitution neighbours having discovery count>=5, same-direction score>=1, effect >=12% of seed effect are included, weighted by relative discovery slope capped at 1. Confirm weighted family count association score >=2. Peak-only arm also requires seed score no lower than eligible Hamming-one neighbors of same sign. All-seed arm allows nonmaximal seeds (not yet a principled shoulder detector). Rank by absolute discovery score times sqrt(min(confirmation score,10)); deduplicate compatible shifted seed cores on both strands with overlap>=min(5, lengths), exact match or <=1 mismatch for overlap>=6. Cap at80. These are heuristic candidate motif families, NOT established distinct TFs, no FDR control; counts and weights may conflate related and unrelated motifs. Confirmation used in catalogue selection and ridge tuning; test untouched. Joint weights fit on pooled discovery+confirmation, after catalogue frozen; ridge alpha selected on confirmation. Standardized kmer ridge uses 10952 columns k=3..7, plus base composition; approximate LSQR. Stronger unstandardized count ridge multiplies each k-mer block by 2^((k-3)/2), tunes penalty; not unit-variance scaling. Greedy comparator selects from SAME already discovered all-seed catalogue using residualized forward additions, confirmation picks prefix, ridge penalty10 on unstandardized columns, so it does not test separate end-to-end discovery. Seed-only uses exact count of each seed in all-seed catalogue. More aggressive anchored merging clusters same-sign cores with overlap >=max(4,min(lengths)-1) and <=1 mismatch (4-base exact only), max over family scores scaled by discovery effect; cap40. This can erroneously merge distinct cores e.g. ACGCG and CGGGTAA. CNN multiscale run exceeded execution limit; no neural benchmark result.

| Method | mean R2 | mean MSE | candidates/columns |
|---|---:|---:|---:|
| Composition | .377628 | 11.721345 | 0 |
| Standardized kmer ridge | .522368 | 8.993342 | 10952 |
| Peak families | .640225 | 6.776116 | 59 |
| All seeds families | .666664 | 6.277598 | 80 |
| Greedy from all-seed catalogue | .665633 | 6.296988 | 57 |
| Seed only | .637639 | 6.824167 | 80 |
| Count-scaled kmer ridge | .655480 | 6.488128 | 10952 |
| Aggressively merged families | .633063 | 6.910899 | 39.333 |

The stronger ridge closes most of the initial advantage. All-seed model narrowly wins mean R2 but not all splits. No demonstrated superiority over tuned CNN, or evidence that 80 families are 80 mechanisms. Allowing nonmaximal seeds helps prediction but increases redundant variants and model size, not a matched-cardinality test.

## Real rare feature: Reb1

Exact strand-canonical CGGGTAA/TTACCCG is found in 110/9900 inserts (1.11%). Recovered as independent peak-family seed in each split, no reference motif information used. Reference match: CGGGTAA/TTACCCG Reb1 https://pubmed.ncbi.nlm.nih.gov/2249986/ (longer CCGGGTAA binding site); ACGCG resembles MCB (ACGCGT), and AAAAA poly(dA:dT) candidate. Labels post hoc, not proof of specific protein or causality.
Reb1 discovery occurrence counts 50,46,63, slopes 4.699595,5.363378,4.555267 (composition-adjusted expression units per count); approximate discovery scores 9.580413,10.615349,10.449914; confirmation family scores 12.484785,11.223467,11.964739. Remove the one CGGGTAA family from the peak-only catalogue; re-tune ridge and jointly refit all others. Untouched test carriers 25,29,19. Results:
| split | all MSE full | all MSE ablated | carrier MSE full | carrier MSE ablated | carrier bias full | carrier bias ablated |
|---|---:|---:|---:|---:|---:|---:|
|0|6.834630|7.111160|13.055015|25.435827|-.324276|-3.474918|
|1|6.665153|6.993768|9.754377|25.254053|-.613082|-3.957518|
|2|6.828565|7.014027|8.241680|22.260547|-.872452|-4.120268|

Mean carrier MSE 10.35036 vs 24.31681, overall 6.776116 vs 7.039652. Carrier mean observed 14.16950, predicted 13.56623 vs 10.31860. This tests rare-feature retention, not causal effect of mutation or whether a conventional optimizer necessarily misses Reb1. Related variants may remain among other families. Test sets overlap across splits, few carriers, no significance claim. Main result: rare motif matters disproportionately for its carrier stratum. Need more sample data to recover long, spaced and weaker motifs, independently measured specificity references and mutation tests; principled seed extension/merging instead of arbitrary count-based families. Compare matched motif count and identical downstream model, tuned CNN and strong k-mer kernel. Abf1 not established here.

This commit preserves numeric summaries and protocol. The exact executed Python scripts and detailed TSV catalogues/results were generated in the working sandbox and supplied as downloads with the conversation; they are not included in this commit. No raw dataset committed.
