# Frozen comparisons before fresh data

The tangent development panel at a801692 ([144 fits](tangent/tangent.zip))
improved mean net from .531 to .860 over still on wide. On edge it moved
.847 to .871 but angle error worsened from .099 to .129. On hard120
it was .357 to .358. Damping **after** exploring was competitive.
The transfer decision is motivated by the wide case, while the original
cases remain primary.

## Synthetic

Seeds 7101–7116, paired and previously unused here. Primary tests at
120:1, ρ=.97, τ=1.65, n=1024 and 256. Test intermediate n=512, original
rare 48:1, wide error at n=1024, weak null at n=1024 and simultaneous
whole-row permutation at n=1024. Same 16 seeds in all conditions.
Keep all 6 requested controls plus anchor_low (simple alternative),
split and fixed (local), tangent, still, damped and screen. In screen
the posterior probability from an initial point detector scales the
proposal displacements **before** evaluating alternatives. This tests
whether a preliminary rejection can be overcome. In damped all proposals
are evaluated before the probability scales final displacement. Use exact
(direct dense) as a numerical and cost reference.

Report raw results, per-seed differences, means, paired bootstrap 95%
intervals (10,000 resamples, RNG 7331), and strong recovery count
(under half error). Primary rule for a convincing gain over the simpler
anchor_low and fixed alternatives is lower clean error AND higher hidden
and net skill. Interpret exploratory paired intervals without multiplicity
claims. Compare movement against still, premature screening against screen
and late attenuation against damped in wide and original settings.
Define a sample-size success as net ≥.75, hidden ≥.75 and clean MSE ≤.002
on a seed. Report success frequencies at all three training sizes and fit
time separately. Unattained targets are censored. No pooling of settings.

## Transfer, a separate feasibility check

Use the official DREAM repository demo_train.txt at f7b2e197f673319aaae3ef460b7f9980f74304af
with SHA-256 277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede.
Never use the identical demo_val.txt. The 5,197 intact 80-base inserts
group into 5,169 connected components sharing any 16-mer on either strand.
This catches exact matches, reverse complements and aligned pairs with
up to four mismatches by the pigeonhole principle. It may miss more
distant relatives and cannot separate experimental batches. This public
demo has been used by earlier project pilots. No official test metric.

Five group-disjoint folds (seed 7421), fit once per training partition.
Use mono- and dinucleotide counts as supplied features. Test the generic
joint bank operator with each 3-mer allowed to specialise in one of three
equal positional bins or use the total count. Equal prior mass over four
alternatives. Retain the mean response (weighted count) per 3-mer.
Compare total only, no 3-mers, and dense ridge with total or binned
3-mers. Select ridge within each training fold using a group holdout
and λ/n in {.0001,.001,.01,.1,1} after training standardisation. No
validation for the new pathway. Include training-label permutations
of whole components within size, test labels untouched. Compare out-of-fold
MSE and R². Treat this as same-assay prediction only. Make no claim of
mechanism identification or tuning against the official competition.
