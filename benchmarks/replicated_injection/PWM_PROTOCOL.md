# Locked experiment 2 · Does a served prior help the sequence task?

## Question

Does independent admission of a change to a fitted sequence model improve clean prediction and weak-effect fidelity over the original network? Can an ordinary blend or a prior alone do as well? Check whether damage from an irrelevant supplied dictionary is avoided. Freeze the question, CPU implementation and budget before the first evaluation seed. The development seed 60003 and smoke-test seeds are excluded.

## Data and isolation

Use the pinned original PWM500 Panel, case pairs, from [the upstream branch](https://github.com/jutaipal/self-abstracting-networks/tree/0f199658c02a44c2a135f702a1a972b6b2ae68e2/benchmarks/pwm500) with [JASPAR 2024](https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt), 628 real matrices, 500 active, 128 decoys, 8 outputs and 96 pair effects. The generator fixes the sampling design and hidden loadings. No fitted model sees active IDs, insertion locations, rates, weights, probe metadata, clean labels or which outcomes are scored as rare. The supplied bank matches that of the simulator and confers privileged information. Raw-sequence CNNs receive no bank. A second bank shuffles columns independently within each matrix, preserves counts and restores both orientations. Its matches may still carry signal.

Use independent panel seeds 60201–60210. Use streams 1, 2 and 3 for training, confirmation and testing. Use paired perturbations from the original stream 4. Test for whole-row collisions including reverse complements. Repeated subsequences and the same motif families across splits are inherent in this IID task. This does not establish new-family, variant, organism or real-assay transfer. The simulator samples latent insertions. It supplies no ground truth for the effect of an arbitrary single-base substitution.

Train on nested prefixes 1536 and 6144 rows with 512 and 2048 confirmation rows respectively. One independent 4096-row test and 16 paired probe backgrounds per accession per panel. All 8 outputs stay together. The large-budget negative control refits from scratch after independently shuffling whole noisy label rows on discovery and confirmation. Its test labels remain real, so use the control for activation under broken association. It is not a null estimate of predictive accuracy against shuffled test labels. With ten panels, these activation counts have low precision.

## Frozen comparisons

- CPU-sized end-to-end CNN with 64 learnt filters and reverse-complement sharing. Optimise for 12 epochs with AdamW, batch 96. Use frozen inference mode for both prediction and the base. No early stopping or test tuning.
- Prior-only baseline using the upstream scan (.65 of maximum log odds) and confirmation-tuned five-value ridge grid. Compare a fixed alternate 16-bit threshold, split-half reproducibility ranking, top-8 fit and a clipped residual tail fit. These templates are manually supplied.
- Best single branch, direct residual addition and unpenalised box-constrained stacking. Compare joint admission around a constant or CNN using the exact same change matrix as the corresponding stack. Include the no-permutation ablation. The new prediction is an additive mixture of changes. The sum of its weights can exceed one.
- Per menu, set alpha .05, 10% reserve and 199 whole-row confirmation permutations. The maximum randomisation test is a complete-null veto. The Gaussian bound concerns repeated measurement noise conditional on the simulated latent effects on the same rows. Neither certifies test performance. Menus and ablations are separate experimental procedures, not repeated chances to pick a deployment after looking at the test set.

Primary comparison is hybrid_safe versus raw_net on real-bank, large-budget clean test MSE and rare weak recovery. Report panel-paired 95% percentile bootstrap intervals (10,000 draws, seed 7113). Compare against tuned ridge, prior-only admission and stacking before interpreting any improvement as synergy. All other comparisons are descriptive. This CPU pilot differs from the full upstream training schedule and cannot replace that leaderboard.

## Scores

Clean and noisy test MSE, noisy R² pooled with per-output centring. Report clean MSE for rows with at least one true output ≥10 in magnitude and its complement. A catastrophe is maximum absolute clean error above 10 on a row. Severity averages that maximum conditional on catastrophe.

For paired insertion probes compare the mean predicted change with the mean actual change, separately for each accession. Recovery requires summed squared error below half the squared norm of the true 8-vector. Report strong, all weak, weak private and low-frequency weak (sampling rate below 1/628) subsets, with mean per-channel squared error on the last subset. Signed sensitivity counts correct direction at ≥¼ amplitude for true changes above .5 in magnitude. Measure decoy RMS and specificity at estimated norm ≤.5. For weak95 add the 95th percentile predicted norm of the first 64 decoys, checked against the other 64. This is a calibration diagnostic.

Archive per-seed predictions' digests, raw metric rows, input and model hashes, loss paths, discovery rankings, chosen weights, runtime and memory. Reconstruct dense arrays from the pinned source and seeds. All numerical work runs locally on CPU with single-threaded numerical kernels per worker.
