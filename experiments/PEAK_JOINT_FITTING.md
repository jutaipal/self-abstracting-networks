# Discovering features before joint fitting

Question: can local maxima and shoulder detection recover overlapping rare modes better than iterative discovery, and does fitting contributions jointly improve prediction? Preserve the original observations; in a Poisson mixture with known background B(x) and mean mu(x)=B(x)+sum_j a_j f_j(x), expected component counts are Y(x)*a_j*f_j(x)/mu(x). Joint EM updates all amplitudes and product-distribution parameters. This is standard mixture fitting, not a novelty claim. Sequential proposal generation followed by joint refitting is reversible and must be distinguished from irreversible masking or freezing.

## Benchmarks (2026-12-15)

14-bit space, independent Poisson bins, background two counts/bin, known number of components, direction-specific Bernoulli products. 12 repetitions per condition. All candidate methods use the same fitting family. Matched filters search the entire residual landscape at two widths (.1,.2), with inverse-Poisson-variance weighting, then refit. The shoulder algorithm searches the original landscape. Multistart fits include matched and subtraction proposals plus three random starts; training likelihood selects the winner. Hard-mask control is a simple radius-two mask, not actual MEME. Independent test counts assess prediction; a separate validation split is used for the optional shoulder gate. Oracle gets true centres for initialization, not true parameters. EM limited to 60 iterations (two modes) or 100 (three modes); no global optimum guarantee.

96 two-mode datasets (84 correctly specified, 12 misspecified), 11 methods, 1056 rows. 36 three-mode datasets, 4 methods, 144 rows. Recovery is centre within one bit of truth, and is distinct from accurate component estimation. Two-mode rare error is L1 between fitted rare and true rare intensities divided by true rare abundance. Poisson KL is against true total intensities, divided by rare abundance, lower better. Independent test gain is log likelihood minus single-component baseline, divided by rare abundance.

Correctly specified two-mode pooled results (84 trials):
- Shoulder + joint: 82/84 recovered, rare L1 .555, KL .0870, test gain .3303.
- Matched filter + joint: 84/84, L1 .547, KL .0793, test gain .3358.
- Greedy frozen: 82/84, L1 .618, KL .1191, test gain .2953.
- Fitted subtraction + joint: 82/84, L1 .589, KL .0877, test gain .3289.
- Ordinary local maxima + joint: 16/84, L1 1.120, KL .3583, test gain .0606.
- Hard mask: 19/84, L1 1.182, KL .3719, test gain .0363.
- Multistart joint: 84/84, L1 .550, KL .0795, test gain .3357.
- Fixed radius-4 NMS + joint: 29/84, L1 1.075, KL .3323, test gain .0834.

At 10:1 and distance 2, freezing common underestimates rare mass (63.2% of truth), whereas shoulder/joint estimates 89.7%; prediction KL .1813 vs .0140. Matched/joint gives the same estimate. At 100:1 and distance 2, corresponding rare mass 64.5% vs 92.9% and KL .0455 vs .0139. These support joint estimation, not superiority of shoulder seeding over other good seeding strategies.

For three modes at abundance ratios 10000:1:1 (separated or overlapping) and 10000:100:1 (overlapping), shoulder-first and iterative matched/joint recovered both minor modes in all 36 runs. Ordinary local maxima recovered both only in the 12 separated runs. In overlapping equal-minor case, rare/mid L1 were .578/.642 for shoulder vs .606/.778 for matched; total KL .0704 vs .0719. Differences small, no claim of statistical superiority. All methods given true K.

Misspecification: dominant intensity is itself an 80/20 mixture of two products with the same centre and different rates in five bits. With only two fitted products, shoulder/joint and matched/joint both recover the rare centre in 0/12. Both improve global test prediction substantially by approximating the dominant feature instead. Even true-centre initialization recovers only 6/12. This is an important failure of feature identification under misspecification and inadequate component budget. A shoulder is evidence against a local product null, not proof of another mechanism.

## Relation to previous work and next step

Sequential masking is known to miss composite motifs (DIVERSITY, https://doi.org/10.1371/journal.pcbi.1006090). coMOTIF already fits coexisting motifs jointly (https://doi.org/10.1093/bioinformatics/btr433), and ProBound progressively introduces modes and jointly optimizes a biophysical likelihood (https://doi.org/10.1038/s41587-022-01307-0). These published programs were not executed here; the controls are generic algorithms. No universal superiority claim. The potential contribution is abundance-robust, local, noise-calibrated proposal generation before joint fitting, especially with uncertain dominant shapes. Test a multi-anchor candidate bank, flexible dominant models (e.g. adjacent dependencies), statistically controlled split/merge, and independently replicated rare-mode detection on actual multi-specificity SELEX. Do not select solely by total likelihood: distinguish predictive fit and recovery of rare mechanisms. A mixture differing only at one coordinate can be exactly represented as one product, so component recovery is not always identifiable. The benchmark scripts and raw TSVs were generated locally; this note and selected aggregate results are preserved here.
