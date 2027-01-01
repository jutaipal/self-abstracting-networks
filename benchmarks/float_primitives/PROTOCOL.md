# Float32 primitive discovery under a prediction constraint

2027-01-01 on math-graph-rank-splits after a75c2af4. This is a pilot on small, previously studied digit classifiers. Freeze these choices before measuring compressed predictions. No tuning on locked outcomes.

## Hypotheses and external checks

1. A pair of input coordinates can share a learned direction across several outputs of a dense float32 layer. Test actual program bytes and scalar operations including all definitions and calls. Keep the original biases, hidden ReLUs and logit head. Charge a raw fallback. Compare to the original lossless archive, half precision storage, low rank and unlearned sum/difference directions. Architecture, labels and training precision remain fixed. No fine-tuning.
2. Compare equal prices against repricing mathematics relative to wiring, in both directions, and both endpoints held fixed. Test the order separately. Use identical proposal counts and a common neutral final bill. An intermediate price is a search aid. Do not attribute gains from a larger portfolio to cycling.
3. Run the four frozen ordinary float32 MLPs (74101–74104), the archived training-label permutation, and four additional float32 training seeds (74201–74204) on the same split. New seeds do not create new independent images. Compare sharing after independently permuting each output's incoming weights at fixed per-column marginal. Include an exact planted example and a near-boundary counterexample.

## Finite search

Use disjoint adjacent input pairs and intervals of 2–16 outputs ordered by projective angle. Compare a literal pair with a shared direction and one amplitude per output. Fit the leading direction by least squares. Allow special unscaled sum and difference directions. All deployed parameters remain binary32. For each fixed price solve the interval problem by dynamic programming. Cost equals graph bytes plus the math price times coefficient bytes plus lambda times squared error divided by the source's mean squared weight. Evaluate 25 geometrically spaced lambdas from 100 to 100,000,000. All schedules get exactly the same lambdas. Use constant 1, 0.5 or 2, and repeat (1, 0.5, 1, 2, 1) or (1, 2, 1, 0.5, 1) five times. Also repeat a cycle at fixed lambda to check for drift. Each pass reads the immutable source. Any advantage concerns proposal coverage, since the optimum within this catalogue at fixed prices has no history.

## Deployment decision

Primary e = 0.01 on the relative Frobenius norm of the full decoded weight perturbation. Also report 0, 0.001, 0.005 and 0.02. At zero keep the original computation. For e > 0 allow a compressed candidate only if the validation set has zero top-class changes and mean negative log likelihood increases by at most 0.001 nats. Select shortest fully charged, unweighted raw bytecode, breaking ties on error then visit order. Include the original as fallback. Report packing separately. No locked outcomes may enter selection.

Measure raw and packed bytes, operation counts, actual class changes, accuracy, NLL, worst recall, calibration, high-confidence errors, margin sensitivity and logit drift on the previous 357 locked images and a new left-shift stress test. Compare to each model's own logits. Count even accuracy-neutral prediction changes. Require no accuracy decrease and NLL increase at most 0.001 for an empirical no-loss result on the ordinary test set, separately per seed. State failures, fallback frequency and limitations. Never treat a small matrix error as a universal prediction certificate.
