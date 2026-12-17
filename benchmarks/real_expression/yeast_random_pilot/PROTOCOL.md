# First real quantitative sequence-to-expression pilot — protocol

17 December 2026. Data: Vaishnav et al., The evolution, evolvability
and engineering of gene regulatory DNA (Nature 2022,
doi:10.1038/s41586-022-04506-6), public app file
https://github.com/1edv/evolution/blob/master/app/Random_testdata_complex_media.txt
Git blob 56bc003786e8b9c8a7789ebccfe2caf9c2e514b3 (3331 unique
sequence/expression rows). Retain exact ACGT sequences with prefix
TGCATTTTTTTCAC and suffix GGTTACGGCTGTT, trim both, remove
duplicate trimmed sequences if any (keep first). Variable insert
length, not asserted to be exactly 80. Labels as supplied. This is a
new small within-library regression split of the authors' test
resource, NOT their official train/test benchmark or a comparison to
published model accuracy. No pretraining or published predictions.

Use three predeclared deterministic row-shuffle seeds 27101–27103,
1800 discovery D, 500 edit-selection C, 400 ridge-selection V,
remainder untouched T. Same splits and short-feature baseline
(length, oriented 3-mer counts) in all methods. Long features:
canonical 6-mer presence, minimum D support 5. Four recursive rounds
of 16 feature channels with joint ridge5 refit after each. Compare
exact-word bank, selective pooling of observed single-mismatch
neighbors with concordant signed residual score (up to 3 neighbors),
full eligible 6-mer ridge, and short-feature only. Pooling scores
unions on D with .3 sqrt(group size-1) penalty. Within-round disjoint
word memberships; across rounds exclude already covered seeds.
Retain parent bank, optionally add up to eight boundary corrections
(single members or observed Hamming-one neighbors) chosen from
top 12 by residual score on D, by complete refitted C prediction
gain >.001. This modest real pilot tests the fitted-model selection
principle, NOT the full Schur-complement conditional ablation.
Final fit D+C, choose alpha 1,5,20,80 on V, evaluate on T once.
Report MSE, R² relative to T mean, Pearson r and channel counts.
No per-mechanism truth or biological claims. No neural baseline,
no matched compute, no OOD or across-cell-type test yet. Splits
overlap across seeds; report descriptive averages, not independent
replications or significance. Fixed protocol before running.
