# A priori shoulder shard detection before fitting contributions (2026-12-15)

User's key distinction: detect all statistically supported local structures on the **original observations**, including shoulders without their own raw local maximum. Do not first fit a dominant mixture component, subtract its contribution, or select feature identities by global mixture loss. Only after freezing identities estimate all contributions together. This experiment separates those stages explicitly. Local template filtering necessarily uses signal amplitude as evidence, but estimates neither global mixture weights nor a parent model during discovery. It does estimate local width from response ratios.

## Reproduce

    node experiments/shard_apriori.js 32 > results/shard_apriori.tsv
    node experiments/shard_apriori_phase.js 32 > results/shard_apriori_phase.tsv
    node experiments/test_shard_apriori_detector.js

Reusable module:
    const {detectFeatures, estimateContributions}=require("./experiments/shard_apriori_detector");
    const catalogue=detectFeatures(discoveryMean, confirmationMean, {standardError:0.0125,method:"shard"});
    const fit=estimateContributions(weightMean,catalogue);

Two independent discovery/confirmation means and a third independent weight mean, 121 uniformly spaced bins in normalized coordinates [-6,6]. Same known common per-bin SE in discovery and confirmation; no raw observations stored. Modes raw_peak, curvature, local_contrast, shard, phase_shard. Feature catalogue contains center, width, local score and scale class, not weights. Weight fit is nonnegative least squares with constant, does not alter catalogue or prune atoms with zero coefficients. Module smoke checked on noiseless fixed profiles (not an independent stochastic validation). Benchmarks use corresponding code, not imports of module. Not integrated with neural training or motifscan C.

## Detector

For each center c and scale s in [.5,.7,1,1.4], take a finite Gaussian template over local radius floor(2.75*s/dx) bins, dx=.1; orthogonalize against monomials degree 0..d with d=1,3,5, normalize to unit Euclidean norm. These are local contrasts exactly annihilating the corresponding polynomial trend (up to floating point error), not global residual subtraction. Compute response by convolution on original profile; use local response maxima, not necessarily maxima of y. Known per-bin Gaussian SE gives a standardized contrast. Width from calibration curve of ratio of responses of adjacent orders at same scale to an isolated Gaussian of candidate width .25..2.0 step .05. This ratio cancels amplitude for isolated Gaussian but overlapping features bias it. Broad candidates from low-order response at largest scale near raw smoothed peak, width >=.65; narrow candidates from smaller scales, estimated width .3.. .8. These are deliberately specified scale bands, not general discovery of arbitrary shape/scale. Confirm same contrast at fixed center on independent means >4 SE on each stream. Raw peak additionally restricts narrow candidates to within .2 of smoothed raw maxima. Curvature uses degree 1 contrast for narrow, local_contrast degree 3; shard adds degree 5 >1.5 SE on both streams and adjacent smaller-scale local max within .3 for s>0. Dedupe centers closer than .45 by strongest score, not by support overlap. Phase variant adds coincidence of degree-5 maximum within .1, width agreement within .15 at adjacent scale and center within .2, excludes narrow centers <.55 from detected broad center. These are heuristics motivated by diagnostic side lobes in pilot 1; fresh seeds in pilot 2. Such separation priors may suppress real close features. There is no calibrated physical-feature false discovery guarantee: independent contrast significance detects reproducible deviations from local polynomial null, including real but noncomponent side lobes/asymmetry. No familywise threshold calibration or automatic scale bank selection. Weight estimation uses 250-sweep nonnegative coordinate descent on centered Gaussian atoms and constant; solver convergence not formally verified. All methods use third stream only for weights. No global mixture fitting or shape changes during detection, and none after weight fit.

## Benchmark

32 seeds each in two experiments, 6 tasks, 3 cumulative checkpoints n=256,1024,4096 per bin per stream, 5 methods = 2880+2880 evaluations. Parent amplitude 1, center jitter +/- .2 and width 1.15 +/- .12. Moderate shoulder .28 amplitude and weak .12, center distance 1.15, width .48 +/- .06; triple adds second shoulder .17 at opposite side distance 1.05, width .42 +/- .05. Resolved component distance 2.9. Null means one symmetric broad feature, not flat noise. Asym one asymmetric feature with left/right widths .82w,1.18w. Gaussian independent noise SD .8 per observation; exact noiseless population MSE averaged across bins. Match centers within .4 and log width ratios within .55 by one-to-one assignment, exact catalogue = matching all and no extra. Does not test amplitude accuracy. Oracle supplies exact true symmetric shapes (asym oracle deliberately symmetric and therefore not an oracle of the true asymmetric function). No real dataset and no unknown learned shape families.

## Results

Pilot 1 n=4096, mean number of detected genuine minor features, pre-weight fit:

| Case | Raw peak | Curvature | Local contrast | Shard | Truth |
|---|---:|---:|---:|---:|---:|
| Moderate | 0 | .188 | 1 | 1 | 1 |
| Weak | 0 | 0 | .625 | .313 | 1 |
| Triple | 0 | .969 | 2 | 2 | 2 |
| Resolved | .906 | .469 | 1 | 1 | 1 |

Shard triple exact 29/32 (90.625%), moderate 6/32 (18.75%) due to extra contrast side lobes despite all genuine shoulders matched. Null no extra for all methods. Asym extra shard .594 per case. Increasing n can increase spurious reproducible contrast peaks; not pure sampling noise. Prediction MSE moderate raw .001169 vs shard .000491; triple .001885 vs .000236; weak .000260 vs .000217. Oracle weights with known identities/shapes yield MSE ~.000004–.000005 for true mixtures, illustrating biased local width/center estimates are a major limitation.

Pilot 2 fresh seeds n=4096:

| Case | Shard recall minor | Phase recall minor | Shard false count | Phase false count | Shard exact | Phase exact |
|---|---:|---:|---:|---:|---:|---:|
| Moderate | 100% | 90.625% | 1.0625 | .28125 | 3.125% | 65.625% |
| Weak | 31.25% | 15.625% | .25 | .03125 | 21.875% | 12.5% |
| Triple | 98.4375% | 92.1875% | .21875 | 0 | 78.125% | 84.375% |
| Resolved | 100% | 93.75% | 0 | 0 | 100% | 93.75% |

Asym extra shard .4375 vs phase .125; phase exact 28/32. Symmetric null all shard and phase cases exact. Phase lower false feature count but loses weak features and worsens prediction on average relative to shard. Loose local contrast detects more weak (.53125) but more false (.75). No single universal threshold. At n=1024 phase moderate recall .469 vs shard .938, so additional shape constraints have appreciable power cost. Retaining provisional hypotheses rather than hard deletion is especially relevant here.

## Implications

Local feature detection before global weight estimation works in this constrained setting; the approach preserves real overlapping candidates even when peak-only detection fails. However, local geometry alone does not uniquely separate components from filter ringing, shape misspecification, or overlapping contributions. The earlier fully joint nonlinear refinements were numerically much more accurate, but are not directly comparable because grid, data and sample size differ. Next benchmark on exactly matched observations against joint refitting/NN-LASSO; record detector-only recall and exact catalogue, then compare fixed catalogue weights vs optional joint refinement that cannot silently erase independently detected identities. Improve local shape identity by multiscale trajectory/calibrated local null using response covariance and multiple contexts; keep weak provisional structures rather than hard pruning. In high dimensional shard space, use directional contrasts/conditional count contrasts on original data and independent replication rather than fit-and-subtract. Need distinguish statistical support for a contrast from evidence for a distinct generating feature. Do not claim general neural superiority or real biological feature discovery yet.
