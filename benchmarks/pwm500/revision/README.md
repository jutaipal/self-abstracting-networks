# PWM500 sequence companion to reversible toy models

Run from this directory using the existing PWM500 environment.

    nohup bash launch.sh pilot > "$HOME/pwm500-revision.log" 2>&1 &
    tail -F "$HOME/pwm500-revision.log"

Choose smoke (CPU), pilot or long (CUDA after CPU smoke). Use PWM500_HOME for the data and environment, PWM500_PYTHON for an installed interpreter and REVISION_HOME for outputs. Defaults are ~/pwm500-runs and ~/pwm500-revision. An absent default installation triggers the original linux.sh smoke bootstrap. Rerun the same command after interruption. Checkpoints are per epoch. Completed jobs are skipped. Preserve directories to resume. Keep about 5 GB for the pilot or 120 GB for the long run including archives. Long includes the two pilot seeds, so use seeds 67003–67008 for independent follow-up.

Audit after completion with the same interpreter.

    nohup "$HOME/pwm500-runs/venv/bin/python" audit.py "$HOME/pwm500-revision/pilot"

Return compact.zip from the corresponding stage. It contains the source, summary rows, training history, panel and manifest. Keep raw.zip locally for the test predictions, intervention differences, checkpoint activations, permissions and targets. Model optimizer checkpoints remain in the output directory.

## Comparison

The companion toy experiment is in benchmarks/recursive_surgery/reflow/history/scores. In both tasks we retain the original features, fit a shared effect and release deviations with graded evidence. The toy model shares coefficients within known pairs. Here each detector starts with an equal coefficient across eight expression contexts. These are different scientific questions. The original PWM500 generator supplies 500 active and 128 decoy real PWM identities, random synthetic sequences, simulated expression and 120:1 extreme coefficient masking. Rates have two levels. They are not a power law. This tests interpolation on new sequences with a shared motif catalogue.

For each seed and budget freeze detector training after half of n observations. A sees sequences and noisy labels only. E has motifteach supervision, I also uses matrix propagation and orthogonality. C scans the supplied full catalogue, including decoys. All use the same second half for analytic readouts. C has no detector fitting. Native CNN predictions use the first half alone. Keep them as diagnostics. Primary matched comparisons are two vs joint, one and shuffle within a bank. Compare final and time_two to evaluate history. The time arms concatenate midpoint and final activations and increase capacity. Paired test probes measure retention, not independent replicated confirmation. Permutations shuffle expression vectors independently within each partition. Checkpoints, test data and probes never supply hits. Validation tracks training, but the recorded temporal paths use fixed epochs.

For standardized detector matrix Z fit ridge W with unit penalty on the mean squared loss. Its row means supply the common effect. On disjoint quarter samples form centered detector cross-products with centered expression contrasts, scaling by detector norm and contrast RMS. The per-feature permission is 0.01 + 0.99 sigmoid(mean over contexts of the two scores' product minus 2). Fit ridge after multiplying columns by the square root of permission and add back only within-row coefficient deviations. Joint sets permission to one, pooled to zero, one repeats the first score, shuffle permutes the second contrast rows. These are soft readout changes on frozen detectors, not end-to-end training through the evidence gate.

## Interpretation

Primary summaries include clean test MSE, signed response at least half the true effect, decoy specificity at absolute response below 0.5, and absolute clean error above three noise SD per sequence-context. Also report p99 and worst 1% absolute errors. A functional detection requires signed success in at least 75% of active contexts. Retention compares final vs corresponding midpoint on the same paired backgrounds. Rare and common present MSE measure intervention difference errors on individual backgrounds. Effect MSE uses background averages. Weak average precision ranks weak vs decoy by maximum absolute mean response, so its random reference is near 490/618. Incidental sequence matches and related PWMs make latent insertion identity ambiguous. Smoke has one background per motif and is only an integration check. Report paired seed differences and permutation outcomes before claiming a mechanism gain.
