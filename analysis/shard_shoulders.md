# Shoulder shards: overlapping features without local maxima

2026-12-15. A local maximum is not a necessary condition for a genuine component of a mixture. This matters for motif discovery and neural feature discovery, particularly long tails of weak overlapping features. Define the null as the prediction of the fitted parent model, not flat background. Score all local directions/templates after removing directions available by adjusting the parent (amplitude, location, width, offset). Refit parent and candidate jointly and require supported predictive improvement on independent observations. This is related to residual matched filtering and nested model selection; not a new general identifiability theorem.

## Implementations and reproduction

    node experiments/shard_shoulders.js 48 > results/shard_shoulders.tsv
    node experiments/shard_shoulder_shape.js 32 > results/shard_shoulder_shape.tsv
    node experiments/test_shard_shoulder_detector.js

Reusable module: require("./experiments/shard_shoulder_detector").detectShoulder(discoveryMean, confirmationMean, {standardError, mode:"shape_control", z:2.326}). Both mean profiles have 61 uniformly spaced bins in normalized coordinates -5..5, known common confirmation SE per bin; default tests two Gaussian components against a flexible asymmetric single component. Other modes peak, residual_peak, residual_scan, conditional, conditional_multi. Returns parent, candidate, fitted model, gain and decision. The module uses the same fitting/proposal code as the second benchmark. Deterministic smoke cases run successfully in JS execution; they use noiseless mean curves for checking behavior, not independent random noise. Not yet integrated with motifscan C or general neural-network training loop. No support yet for arbitrary feature spaces, heterogeneous count noise, negative components, recursive mixtures beyond two components, or unknown parent families.

## Design

Synthetic one-dimensional profiles 61 bins, x=-5..5, positive Gaussian parent amplitude 1, center jitter +/- .2 and width 1.15 +/- .12, baseline .1. Added component width .48 +/- .06, random side, separation 1.15 (shoulder amplitude .28 or weak .12), or 2.9 (resolved amplitude .35). Null contains one symmetric Gaussian. Asymmetry control contains one asymmetric Gaussian (width .82w on left, 1.18w on right) and no separate component. Independent training and confirmation mean profiles, each n independent Gaussian observations per bin, per-observation SD .8. Cumulative means at prespecified checkpoints. Seeds 0–47 (n=8,32,128), 48–79 (n=128,512,2048). 2880+1920 evaluations. Population MSE evaluated on noiseless profile, not used to select. Matching requires candidate component center within .4, log width ratio within .55, other center within .45. This does not require amplitude accuracy. The shoulder group occasionally has two local maxima; strict one-maximum subset reported separately.

Fit parent by grid + local continuous-coordinate refinement, including amplitude and constant. Candidate locations/widths searched by normalized residual correlation. Peak control restricts initial centers to smoothed raw-profile maxima; residual_peak restricts to smoothed residual maxima. All refine jointly, so controls can move off starting peaks. Conditional projects out parent's local tangent (constant, amplitude, shift, width). Conditional multi uses up to 4 distinct starts and chooses training SSE. Shape control compares same two-Gaussian proposal to single asymmetric Gaussian fitted on discovery. Independent confirmation paired SSE improvement threshold 2.326 times known SE = 2*sigma/sqrt(n)*norm(pred_child-pred_parent). Conditional on training, one-sided 1% test of expected gain <=0 for independent Gaussian confirmation errors. Not familywise controlled across repeated checkpoints/methods; imperfect parent estimation and model misspecification can make additional components improve predictions under physical one-component truth. No explicit MDL or causal claims. Candidate grid and shape family supplied. True overlap is identifiable only within model assumptions.

## Main results

At n=128 in first pilot, shoulder recovery peak 1/48, residual_peak 12/48, residual_scan 12/48, conditional 11/48. Weak shoulder conditional 1/48, others 0/48. All 4 methods reject symmetric null on all 48 runs at all checkpoints. Resolved peak recovery 42/48 raw peak vs 47/48 residual scan at n=128. Projection does not consistently improve on residual scanning.

Follow-up with 32 fresh seeds, mean correct component recovery (percent):

| Case / n | Raw peak | Residual scan | Conditional | Shape control |
|---|---:|---:|---:|---:|
| Shoulder 128 | 0 | 9.4 | 18.8 | 9.4 |
| Shoulder 512 | 6.3 | 87.5 | 87.5 | 59.4 |
| Shoulder 2048 | 6.3 | 100 | 100 | 100 |
| Weak 512 | 0 | 15.6 | 12.5 | 9.4 |
| Weak 2048 | 0 | 68.8 | 68.8 | 62.5 |

Strict single-maximum subset (30 of 32 shoulder trials), n=2048: raw peak 1/30, residual scan 30/30, conditional 30/30, shape control 30/30. Weak shoulder has one peak in all 32; conditional multi identical recall to conditional at all checkpoints. No compelling advantage from multistart or projection in this simple geometry. Symmetric null zero accepted in all 32 at every checkpoint for all 5 methods.

Asymmetry (one genuine physical feature) falsely split at n=2048 by residual scan/conditional/conditional multi 32/32, raw peak 1/32, shape control 2/32. The extra feature improves prediction under misspecified symmetric null, so this is not a statistical false positive against the fitted prediction null. Shape control sacrifices moderate-data shoulder sensitivity but removes most artificial splitting. A more flexible parent can also absorb real minor features, so compare explicit alternative generative explanations. In synthetic test the asym shape is in the candidate family; no guarantee for arbitrary curves.

## Integration direction

Use residual shard scanning without local-maximum prerequisite, keep provisional evidence for weak directions, jointly refit competing overlapping primitives and retain parent-shape alternatives. Generalize to DNA sequence-space using existing PWM/ADM prediction of enriched sequence counts; scan residual k-mer contrasts or score tests at all plausible seeds including nonmaximal shoulders. Use independent discovery and confirmation or calibrated null bootstrap, Poisson/overdispersed multinomial covariance including shared counts and model uncertainty; do not directly apply Gaussian equal-variance threshold. For neural nets, project candidate operation output/Jacobian against existing adjustable directions in prediction space, then test actual nonlinear joint fit (not only a tangent approximation). Do not require orthogonality of biological features; residualization is for testing incremental information, not a claim that the features are physically independent. Preserve a dominant parent and allow overlapping descendants rather than assigning each observation exclusively to one feature. Need true independent assay data and matched model-selection baselines before biological or neural performance claims.
