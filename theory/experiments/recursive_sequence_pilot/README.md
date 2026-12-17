# Recursive discovery on two sequence tasks — initial pilot, 17 Dec 2026

## Question
Does repeated conditional feature discovery after quantitative fitting recover features obscured by dominant effects, and do shared motif-family representations and conditional features add predictive value? This is a deliberately small feature-regression test of the learning schedule, not a CNN rewrite, proof of statistical significance, or a full test of self-abstraction.

## Protocol
Source benchmark.js was committed before execution (4e9d565). The identical JS benchmark function was executed in the conversation tool runtime; the standalone Node wrapper was not independently run. No dependencies other than Node for reading files. Run:

    node benchmark.js /path/to/STARRseq_promoter_80bp.seq /path/to/80bpshuffled.seq > reproduced.json

Synthetic: three independent 6500-sequence datasets, seeds 9101–9103 (split seeds 8101–8103). Random 80-bp DNA with six planted 7-mers at fixed positions, implantation probabilities .50,.12,.08,.06,.045,.10. Response computed from actual canonical motif occurrence, not implantation flags: strong coefficient 12, weak coefficients 1.5,-1.5,2,2 and gated product coefficient 3 between the strong motif and sixth motif; Gaussian noise SD 1. Fixed positions simplify the problem. Noise variance 1 is the Bayes MSE for this generator.

Real: autoseed commit dbb1489, STARRseq_promoter_80bp.seq blob cd89e9ccbc6593309c3ee22a91bce2839af1a44c and 80bpshuffled.seq blob 8277f670ff073c4f1e808bba4148f8fccd84baf5. First 6085 valid 80-bp records from each, filtering log lines. All 6085 corresponding pairs have identical mononucleotide composition; order assumed to identify the original/shuffle pair. Random 70/30 split at pair level, 4259 training and 1826 test pairs per seed. No measured expression values; task is ranking active reads above composition-matched shuffled reads. Three random splits of the same pairs, not independent datasets. Duplicate sequences or reverse complements across distinct pairs were not excluded; this may inflate apparent generalization. The prefix is not a random sample of the full library.

Candidate dictionary: all canonical exact 7-mer presence and presence in either half of the 80-bp sequence; four motif families constructed on training data only by descending absolute marginal score, separating seeds by one-substitution/one-shift neighbourhood, pooling same-sign neighbours with at least 45% of seed score; binary union for each family; interaction of highest-scoring family with each exact motif. The synthetic primary family was a singleton in all seeds (CCGGAAC); real primary ACTTCCG family contained nine words. This is a simple heuristic pooling rule, not a Huddinge watershed or statistically confirmed motif catalogue. Minimum 12 nonzero training entries. All models select 24 columns, with same ridge penalty (2), same 25 coordinate-descent sweeps per fit. Family and gated features have greater internal complexity than individual k-mers; final column count is not total computational/description complexity. Real uses signed paired feature differences and target 1, no intercept; test AUC uses individual-read scores. Synthetic uses intercept and ordinary squared loss. No validation tuning; no independent feature confirmation. Candidate discovery/fitting use same training rows; held-out metrics evaluate prediction only.

Methods: one_pass chooses 24 highest marginal standardized moments; broad_bank restricts to 120 top marginal candidates then selects four at a time with residual updates; recursive_exact searches all exact and positional features; recursive_full searches full dictionary including family and gated features; greedy_full is ordinary one-at-a-time residual selection with same dictionary. All selected weights jointly refitted each step. No matched runtime (greedy fits more frequently); no dense or penalized CNN baseline. The broad bank is a strong restricted recursive control, not a one-pass catalogue followed only by a final fit. The full dictionary is constructed once on training data, not reconstructed every round.

## Results (means over three seeds/splits)
| Task | Method | Held-out MSE | AUC | Pair accuracy | Weak motif recall /5 | True gate selected fraction |
|---|---|---:|---:|---:|---:|---:|
| synthetic | one_pass | 2.290242 | — | — | 0.000000 | 0.000000 |
| synthetic | broad_bank | 1.446269 | — | — | 5.000000 | 1.000000 |
| synthetic | recursive_exact | 1.261093 | — | — | 5.000000 | 0.000000 |
| synthetic | recursive_full | 1.039638 | — | — | 5.000000 | 1.000000 |
| synthetic | greedy_full | 1.054118 | — | — | 5.000000 | 1.000000 |
| Sahu | one_pass | 0.837426 | 0.638626 | 0.641475 | — | — |
| Sahu | broad_bank | 0.804981 | 0.669283 | 0.666758 | — | — |
| Sahu | recursive_exact | 0.828304 | 0.633724 | 0.634903 | — | — |
| Sahu | recursive_full | 0.806616 | 0.670517 | 0.666758 | — | — |
| Sahu | greedy_full | 0.803291 | 0.672771 | 0.671869 | — | — |

Full selected features and split-level metrics in results.json, committed at 2f90d56. summary.tsv generated from those records. Weak motif recall counts a selected exact, positional or gated column with the planted word, not independent statistical confirmation or correct grammar; true gate requires selected product with the correct primary seed.

## Interpretation
Synthetic: recursive_full recovers all five weak motif identities and the true gate in all three seeds, MSE close to noise variance. One-pass recovers none of the five. Broad_bank also recovers all five and gate, but is worse in test risk. Ordinary greedy full-dictionary residual selection is essentially as good as batched iterative full selection; this does not establish an advantage over classical forward/OMP-style fitting. Recursive_exact lacks the gated representation and has higher MSE. Primary family singleton, so the improvement cannot be attributed to pooling motif variants.

Real: recursive_full improves over one_pass and recursive_exact on mean AUC and selects all four learned families in each split. The broad restricted bank and greedy full control are competitive; the broad bank beats recursive_full on split 8101, loses on the other two. Thus no clear general advantage of unrestricted recursive search. Almost no gated features were selected by iterative methods. This is consistent with the earlier largely additive sequence pilot, but absence of selection does not prove absence of regulatory grammar. Real pair discrimination cannot establish prediction of measured expression.

## Next
Use an untouched grouped test set and independent confirmation of feature proposals (or cross-fitting), then evaluate a CNN with learned motif variants and context-specific gates on quantitative STARR expression. Compare matched compute and total representation cost against greedy/boosting and strong jointly trained models. Test whether actual graph replacement or pooling increases sensitivity beyond merely subtracting fitted predictions, with known rare interactions and private effects on synthetic data. Preserve raw records and negative controls. 
