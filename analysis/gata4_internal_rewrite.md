# Real DNA-binding CNN: internal filter rewriting (2026-12-15)

## Data provenance and caution

Data are public example files in the [DNAffinity repository](https://github.com/Jalbiti/DNAffinity), associated with the [DNAffinity paper](https://doi.org/10.1093/nar/gkac692) (consult the paper/repository for original experimental provenance). The repository README identifies Gata4_training.txt as the uPBM example.

- test_data/Gata4/Gata4_training.txt, Git blob 84f6017c919ab1ef84fd4a226835ca1cbd24731e (5511 rows).
- test_data/Gata4/SELEX_test.txt, Git blob 6ee3e8223bf8ab20a0db4d7427d3a3321a55360b (5511 rows).

**The second file is NOT validated as an independent SELEX assay.** Of 2992 exact-string overlapping data rows, 2268 have exactly the same numerical score (overlap Pearson .839). The upstream SELEX regressor instead reads 4.txt, which is not the same file. The top entries in 4.txt have ETS-like rather than obvious GATA-like sequences; this is not proof of TF identity and we did not use 4.txt. Do not claim cross-platform performance from these experiments. Output columns named selex_pearson/spearman refer only to the unverified second-file diagnostic. They are retained for reproducibility. No claim of independent biological replication even for the held-out PBM sequences: scores are processed examples with upstream alignment/selection, not raw measurements.

Reverse complements are grouped by lexicographically canonical 10-mer, with scores averaged. 4935 unique PBM groups, 4948 unique second-file groups, 2425 second-file groups not in the entire PBM set. No test group enters training. The supplied 10-mers may reflect upstream selection; a sequence split alone does not eliminate all assay or motif-selection leakage.

## Reproduction

Node.js, no dependencies. Obtain the two upstream example files, verify their Git blob hashes above. Run from repository root:

    node experiments/gata4_internal_rewrite.js Gata4_training.txt SELEX_test.txt 3 > results/gata4_internal_rewrite.tsv
    node experiments/gata4_gauge_wake.js Gata4_training.txt SELEX_test.txt 5 > results/gata4_gauge_wake.tsv
    node experiments/gata4_soft_collapse.js Gata4_training.txt SELEX_test.txt 6 > results/gata4_soft_collapse.tsv

These are executed experiments (in JavaScript), not proposed results. All per-seed rows are committed. Inputs are not redistributed. The small CNN has 8 width-six filters, strand-symmetric global max/ReLU pooling, linear output. Dense: 209 stored scalars. Rank-three first convolution W=UV: 113 scalars, including output and biases; parameter count, not MDL, FLOPs or independent degrees of freedom. It is implemented by reconstructing filters, not accelerated convolution. Adam-like optimization, fixed learning rate .008, mini-batches 32, L2 .001. The positional mono/adjacent-dinucleotide baseline is sparse SGD with a small regularization grid, not exact optimized ridge or a strong exhaustive motif baseline. It is strand-canonicalized like the CNN but lacks explicit strand-symmetric pooling. This may disadvantage it. No hyperparameter search on test scores. Models fixed rank, not autonomous selection. Small sample of seeds; test splits overlap across seeds, so not independent biological replicates.

## Experiments and held-out PBM Pearson correlations

| Method | Repeat same training set, 3 seeds | Disjoint wake batches, 5 seeds | Central 4-mer group holdout, 6 seeds |
|---|---:|---:|---:|
| Dense | .582 | .587 | .263 |
| Direct compact | .570 | .557 | .285 |
| Mid-training learned SVD rewrite | .570 | .581 | .289 |
| Gauge-normalized SVD rewrite | — | .580 | .270 |
| Random immediate rewrite | .559 | .466 | .221 |
| Post-training truncation (no recovery training) | .462 | .496 | .266 |
| Dense replay | — | .592 | .295 |
| Gauge rewrite + replay | — | .587 | .276 |
| Exact expansion + gradual residual collapse | — | — | .214 |
| Random exact expansion + gradual collapse | — | — | .172 |
| Positional SGD | .461 | .453 | .203 |

First pilot: 1000 training, 350 validation, 3585 test, 6+6 epochs on same training set, random sequence-group split. Second: first 500 and second 500 disjoint, 12 epochs each; replay sees all 1000 during second phase for 6 epochs, same number of examples/updates approximately (batch rounding differs). Training label normalization uses all 1000 in the first two pilots, so it has access to a scalar summary of second-phase labels; no test labels enter normalization. Third uses first wake batch only for normalization. Third groups by canonical central 4-mer at positions 4–7; randomly partitions groups 65%/15%/20%, training capped at 1000, validation at 350. Test sizes 2382, 967, 2353, 1797, 419, 905; validation 300–350. These are central sequence groups, not proven biological motif families. Different group composition induces variability in task difficulty. All methods paired within split. Random immediate rewrite starts from raw filters in pilot one and gauge-normalized filters in pilots two/three; compare it most directly to the corresponding gauge-normalized method. Direct model receives same wake updates but no dense pretraining.

Gauge rewrite: subtract mean across A,C,G,T at each position, add removed means to bias. Algebraically exact for one-hot input. Max validation prediction difference 8.88e-16 (pilot two). This did not improve prediction over raw SVD. Exact expansion W=UV+E, E=W-UV: max prediction discrepancy 2.22e-16 (pilot three). During second wake, all U,V,E are trained, E is multiplicatively reduced after each epoch to zero (linear schedule for an unchanging E); collapse discards E. This is forced collapse, not evidence-based residual selection. Both exact expansion variants perform worse than immediate learned truncation, despite exact initial function. Extra trainable parameters during expansion make compute and capacity different; compare random expansion control. No claim that all gradual schedules are worse. Post-training truncation has no recovery training, so its lower performance does not establish a general advantage over standard fine-tuned compression.

Group holdout: direct versus learned immediate rewrite mean Pearson .285 vs .289; learned wins 3/6 seeds. Spearman .316 vs .306 respectively. Dense replay .295 Pearson/.316 Spearman. No consistent advantage of structural learning over direct compact or replay. Compactness alone is established for this fixed rank; not reliable predictive superiority. Do not compare absolute scores across the three different protocols as a learning curve.

## Next experiment

1. Replace forced elimination of E with competing residual representations (none, shared rank-one, sparse particular, full residual); choose supported components on independent wake contexts, cost in a common representation metric. Preserve actual residuals that improve prediction, not simply low rank for its own sake. Include a directly trained matched architecture and equally fine-tuned posthoc compression.
2. Use activation-weighted/filter-output error rather than Euclidean weight SVD; actual downstream learning potential should drive discovery. Distinguish shared motifs from a linear span of filters and ensure new primitives can be reused across tasks.
3. Obtain verified independent experimental replicates or raw SELEX counts and a test split frozen before model development. Use stronger PWM/k-mer/kernel and CNN baselines, repeated independent datasets and representation-matched controls. Do not tune on the exploratory PBM group holdouts above.
