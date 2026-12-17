# R011 — Sahu GP5d promoter motif map: completed

Protocol/source 2bdeb8d, raw data 55d5403, successful [workflow 50049060873](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50049060873). [Exact input manifest](sahu_r011/input.json), [motif catalogue](sahu_r011/motifs.json), [metrics](sahu_r011/metrics.tsv), [mixed maps](sahu_r011/comparison.png), [promoter-only maps](sahu_r011/signal_only.png), [cluster descriptions](sahu_r011/signal_cluster_features.tsv). 50,787 original matched pairs, 135 rejected duplicate pairs in RC grouping, 25k sampled; 15k/5k/2k pairs used for discovery/confirmation/evaluation (3k unused). Signal vs shuffled labels used only in motif discovery/confirmation and evaluation, not map layout. All 19 proposed PWMs passed matched discordant-pair tests with Holm correction. Some motifs are redundant: indices 10 and 11 are reverse-complement seed variants with identical carrier counts and p-values; multiple ETS, p53-like and ACGT variants. Do not equate 19 matrices with 19 mechanisms.

| Method | Held-out signal-neighbor AP |
|---|---:|
| GC | .499801 |
| Raw canonical 5mer SVD30 | .634311 |
| Raw 5mer UMAP | .619854 |
| Full motif space | .694228 |
| Motif UMAP | .679355 |
| Balanced motif space | .692703 |
| Balanced motif UMAP | .670103 |

Biological example demonstrates modest improvement over this raw kmer baseline, not universal advantage. Unweighted beats balanced for this endpoint. Promoter-only HDBSCAN on raw kmer UMAP: 1198/101 clustered, 701 noise; small group enriched in CCGGAAGT and TTCCGGAA. Balanced motif UMAP: 1785/100 clustered, 115 noise; small group CATG-N6-CATG mean empirical evidence 3.359 vs global .630, GCCC-N3-CATG 2.315 vs .578, GGGCATGT 1.687 vs .563. These are descriptive clusters; map density and correlated motifs may produce artificial groups, no subtype ground truth. Shuffled controls are sequence-derived, not inactive measured promoters. Mono composition identical per pair, but shuffle may change other sequence statistics. Paired enrichment does not establish causal transcription or quantitative activity effects. Strand canonicalization loses orientation and positional TSS information. Only a single split and one shuffle per original, no generalization across experiments. Next test composite spacing associations conditional on individual motif evidence and unspaced pairs, with independent confirmation and matched-pair prediction, not activity regression. Preserve this distinction.
