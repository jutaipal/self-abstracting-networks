# Matched comparison of a priori shards and mixture-fitting competitors

2026-12-15. All methods use identical observations within each seed. The new anchored shape refinement keeps every detected identity, including those whose amplitude becomes zero.

## Reproduce

    node experiments/shard_apriori_competitors.js 8 > results/shard_apriori_competitors.tsv

Eight fresh seeds x five tasks x eleven methods = 440 evaluations. A larger run with 12 seeds and two checkpoints exceeded execution limit; reduced pilot uses eight seeds at n=4096. Synthetic 121 bins [-6,6] in .1 steps, three independent Gaussian mean profiles (discovery, confirmation, weight/shape fitting), known common SD .8/sqrt(4096) per bin; exact distribution of means simulated directly. Noise-free population MSE across bins; truth used only for evaluation. Match centers +/- .4, absolute log width error <.55. Truth one symmetric component (null), one asymmetric component (.82w left, 1.18w right), moderate shoulder .28 amplitude, weak shoulder .12, triple adds .17 opposite-side shoulder. Dominant amplitude 1. Model family positive Gaussians and constant, except asym single-component competitor and oracle know split-width shape. No real network/biological data.

Methods:
- Raw peak, local contrast, shard, phase shard call committed detector module unchanged. Identities (centers/widths) fixed before third-stream NNLS; zero weights do not remove catalogue entries.
- Anchored refinement of shard and phase shard: on third stream jointly refine center and width within +/- .3 of detected center and [.65,1.5] times detected width (bounded globally [.25,2.2]). Four decreasing coordinate steps, two sweeps each; NNLS recomputed jointly for all components. No new or removed identities. Unlike fixed-shape methods, refinement uses third data for shape as well as weights; this is extra flexibility, not isolated comparison of initial detection.
- Frozen proposals: sequential residual subtraction on discovery with previous shapes/amplitudes frozen during proposals; independent confirmation chooses among 1/2/3 atoms; final weights jointly refit on third stream, so not purely frozen prediction. Iterative refit: same proposals but all shapes/weights refitted at each addition. Joint: diverse pair search and direct triple search on 198 Gaussian dictionary atoms (direct triples use coarse two-width subset), refine candidate shapes, select with same confirmation gate. All three choose symmetric/asymmetric single parent using confirmation and final weights refit on third stream. Search approximate; no claim of global solution. Confirmation reused across decisions; not a controlled familywise test.
- Nonnegative L1 regression uses 198 fixed atoms; warm coordinate descent 40 sweeps per lambda [8,4,2,1,.5,0] times discovery SE and atom norm. Select by confirmation MSE; rerun path on third stream at chosen penalty. Zero penalty permitted. Active dictionary support measured after third-stream fitting and not comparable to an independently established feature catalogue. Solver convergence not verified; no component clustering/refit baseline yet.
- Oracle knows true centers and shapes (including asymmetric), learns amplitudes/intercept only. Third-stream NNLS 100 coordinate sweeps. No exact optimality guarantee for any numerical fit. Different shape/search freedoms among methods are intentional and should be considered when interpreting comparisons.

## Mean population prediction MSE (units 1e-6)

| Method | Null | Asym | Moderate | Weak | Triple |
|---|---:|---:|---:|---:|---:|
| Frozen proposals + joint weights | 10.2 | 131.9 | 425.7 | 82.4 | 442.8 |
| Iterative joint refit | 10.1 | 36.2 | 16.1 | 22.4 | 21.0 |
| Joint search | 10.1 | 26.6 | 17.7 | 19.0 | 27.2 |
| Raw peaks | 68.8 | 675.7 | 1184.6 | 264.3 | 1872.9 |
| Local contrast | 68.8 | 466.5 | 391.7 | 230.9 | 307.3 |
| Shard fixed | 68.8 | 577.0 | 431.8 | 246.9 | 307.3 |
| Phase shard fixed | 68.8 | 610.1 | 560.9 | 254.0 | 900.7 |
| Shard anchored refinement | 5.0 | 323.4 | 10.5 | 134.2 | 28.1 |
| Phase shard anchored refinement | 5.0 | 467.4 | 9.2 | 158.0 | 328.5 |
| Nonnegative L1 | 12.7 | 17.1 | 16.5 | 15.4 | 13.3 |
| Oracle | 2.3 | 2.5 | 2.3 | 2.3 | 4.0 |

## Exact feature catalogue / mean count

| Method | Moderate | Weak | Triple |
|---|---:|---:|---:|
| Frozen proposals | 0/8 / 2.625 | 2/8 / 2.125 | 1/8 / 3 |
| Iterative refit | 7/8 / 2.125 | 6/8 / 2 | 8/8 / 3 |
| Joint search | 8/8 / 2 | 6/8 / 2.125 | 7/8 / 2.875 |
| Local contrast | 0/8 / 3.375 | 1/8 / 2.125 | 8/8 / 3 |
| Shard | 0/8 / 3.25 | 1/8 / 1.625 | 8/8 / 3 |
| Phase shard | 6/8 / 2.25 | 1/8 / 1.25 | 5/8 / 2.5 |
| Nonnegative L1 | 0/8 / 29.25 | 0/8 / 25 | 0/8 / 29.875 |

Shard detects both true moderate components in all 8 trials but averages 1.25 additional identities; phase retains both true components in all 8 and averages .25 extra. Shard detects only 2/8 weak shoulders; phase 1/8. Local contrast matches 3/8 weak shoulders with more false features. Shard matches all three triple identities in all 8; phase matches 20/24 total including all 8 dominant (12/16 minor features), 5/8 exact. In this pilot refinement preserves catalogue cardinality and does not change match rates on the three mixture tasks. L1 matches each true component to some active atom, but redundant representation is not exact identity recovery. Null 0/8 extra for shards vs 1/8 iterative and 2/8 joint; asym 4/8 shard extra vs 2/8 phase extra and 6/8 iterative extra (one-component shape family imperfectly optimized). Refinement cannot repair a missing feature or convert Gaussian atoms into a genuinely asymmetric shape. Small seed count and no confidence claims.

## Conclusion

Large improvement when a priori identities are followed by constrained joint shape refinement: competitive moderate shoulder and triple prediction with a small feature catalogue. Fixed shapes biased by overlap, and excessive scale-consistency requirements lose real weak features. Joint residual fitting and joint search currently recover very weak shoulders much better; NN-L1 predicts very well with dozens of atoms. A priori discovery not generally superior. Do not equate catalogue false positives with active coefficient count; support and prediction differ. Next include additional noise/sample sizes, overlap and strength grid rather than fixed shape bands, flexible local parent shape hypotheses, a calibrated contrast covariance null and provisional weak hypotheses, and stronger merged/refit L1 and joint optimizer. Then test real features across multiple contexts. All commits on grokking-testbed; motifscan unchanged.
