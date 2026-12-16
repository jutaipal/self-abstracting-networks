# Feature detection: covariance-aware contrasts and geometry-conditioned proposals (2026-12-15)

Goal: improve detection of genuine weak, overlapping features *before* estimating mixture weights. Previous module remains unchanged. New experimental option: experiments/shard_geometry_detector.js, detectGeometryFeatures(discoveryMean, confirmationMean, {standardError, method:"union"}). The same 121 normalized bins [-6,6] as the original detector; no weights or global mixture fit during detection. It does use broad geometry from the original local detector to construct contrasts on the full profile; algebraically this projects out a nuisance subspace, not a fully model-free local detector. Weak features are not selected by global prediction error. The existing estimateContributions can subsequently take the catalogue. Deterministic smoke cases checked in JS execution (noiseless curves, not statistical validation).

## Reproduce

    node experiments/shard_gls_detector.js 32 > results/shard_gls_detector.tsv
    node experiments/shard_direct_contrast.js 32 > results/shard_direct_contrast.tsv
    node experiments/shard_contrast_union.js 32 > results/shard_contrast_union.tsv
    node experiments/shard_contrast_stress.js 32 > results/shard_contrast_stress.tsv
    node experiments/test_shard_geometry_detector.js

4,032 + 4,032 + 5,184 + 4,032 = 17,280 recorded detector evaluations. Four distinct 32-seed sets. Common profiles: 121 bins, independent Gaussian discovery and confirmation means with observation SD .8, sample sizes 256/1024/4096 per bin per stream. Nested means simulated exactly from independent Gaussian increments. Matching one-to-one within .4 center and .55 absolute log width tolerance; minor recall excludes dominant. No contribution fitting or prediction error in benchmarks. Flat null is constant; symmetric null contains one broad feature; asymmetric null has split left/right width .82/1.18 times parent. Moderate/weak/very weak .28/.12/.06 amplitude relative to parent amplitude 1, narrow widths .48 +/- .06, displacement 1.15 or .8 (close) or 2.9 (resolved); triple adds .17 shoulder opposite side at displacement 1.05. Broad parent width 1.15 +/- .12, center +/- .2. Stress broad width .85–1.60, wide minor .7 +/- .09, equal width identical to parent with offset 1.5, tail null uses (1+u^2/4)^-2, smooth skew uses Gaussian*(1+.25*tanh((x-c)/.6)). For non-Gaussian nulls matching uses nominal Gaussian width; false count measures unmatched catalogue entries, not a general physical significance guarantee. All models supplied narrow/broad scale priors; no real data, learned features or general neural benchmark.

## Method and failure of simple covariance combination

First pilot orthonormalized eight overlapping local polynomial-annihilating kernels to account for noise covariance, and matched narrow-template signatures in the whitened contrast space. Geometry variant additionally projected out broad amplitude/shift/width directions from that space; robust added skew and higher derivatives. At n=4096, previous shard weak recall .344 vs GLS 0; symmetric null extra features 0 vs 1.375; geometry/robust weak recall 0 as well. Too few remaining contrast directions and side lobes/misspecification dominate. Whitening is not a solution by itself.

Second pilot operated on original bins rather than compressed contrast coordinates. From detected broad center/width, form nuisance span B = {constant, g, u*g, u^2*g}, u=(x-c)/w. For candidate template h compute q=(I-P_B)h and signed score q^T y/(SE*norm(q)). Discovery scans centers and widths [.35,.4,.45,.5,.55,.6,.7,.8]; confirmation uses identical chosen template. Local maxima in standardized score >3.5 discovery, >2.5 confirmation, center distance >=.45 from broad; min projected norm .1. Null is exact only if broad shape is in span, broad geometry estimated from discovery, and thresholds are heuristic rather than calibrated multiple-test control. Higher-order broad derivatives (direct4, direct_asym) removed too much signal and/or created artifacts. At n=1024 direct2 weak recall .969 vs old shard .188, but .531 false features per profile. At n=4096 direct2 recall 1 vs old .438, but 1 extra per profile and two extra on asymmetric null. More flexible nuisance projection is not automatically better.

Third pilot: many false direct2 candidates choose width at upper search boundary .8, so reject widths >=.75 (interior). Union adds previous phase-consistent narrow proposals not within .45 of existing candidates. This decision exploits narrow-shoulder prior, fixed before third pilot; not an optimal general criterion. At n=4096:
| task | old shard minor recall | phase recall | interior recall | union recall | union mean false |
|---|---:|---:|---:|---:|---:|
| moderate | 1 | .938 | 1 | 1 | .156 |
| weak | .156 | .063 | 1 | 1 | .031 |
| very weak | 0 | 0 | .969 | .969 | .031 |
| close | 1 | .875 | 1 | 1 | 0 |
| triple (fraction of 2 minors) | .984 | .875 | .734 | .938 | 0 |
| resolved | 1 | .938 | 1 | 1 | 0 |

At n=1024 interior and union detect all weak shoulders vs shard 3/32; very weak 7/32 vs shard 1/32. At n=4096 very weak exact catalogue 30/32, moderate union 27/32 (interior 32/32), weak union 31/32 (interior 32/32), triple union 28/32 vs interior 15/32. Flat and symmetric null zero false entries for all. Asymmetric null union mean .156 extra vs phase zero. Improvement on this restricted family, not universal statistical significance. Candidate width prior, not only covariance, is responsible for false candidate rejection.

## Stress test: limitations

n=4096 on fourth seed set:
| task | old shard minor recall | union recall | union false features / case |
|---|---:|---:|---:|
| weak, variable broad width | .406 | 1 | .094 |
| wider shoulder | .281 | .813 | .031 |
| equal-width overlapping | 0 | 0 | 0 |
| single broad Gaussian, variable width | n/a | n/a | 0 |
| single heavier-tailed feature | n/a | n/a | 1.969 |
| single asymmetric feature | n/a | n/a | .25 |
| single smooth skew feature | n/a | n/a | .969 |

The original shard produces no extras on tail/smooth-skew nulls. Geometry-conditioned null is misspecified there; more evidence supports reproducible false component hypotheses. Do not equate significance against a restricted shape null with proof of a distinct feature. Maintain geometry and original phase detectors separately; union is experimental, not the default replacement. The sharp narrow-width filter fails similar-scale overlap, by design. Need flexible **locally specified** null families and multiscale consistency that does not require narrow vs broad separation; use calibrated contrast tests on multiple independent contexts, with shape-null conflict retained as provisional evidence. Test against heavy tails, skew, broad mixtures and real biological landscapes. No general superiority claim. No motifscan edits.

Commits: fdb0878 (GLS), 1c8f88b (direct contrasts), 00ecfa5 (interior/union), 207decb (stress test).
