# A second route to the rare switch

## Before testing

The first follow-up recovers a direction from the response multiplied by a provisional common rule. Its performance falls when nuisance coordinates have the same variance as useful ones. Test a different route on fresh seeds. A sum of independent binary features takes evenly spaced values. Can the entire input matrix constrain a noisy estimate of that sum, even on cases that never activate the exception?

Fix a sign rule with three, four or five switch coordinates. Compare hidden signs with continuous Gaussian switch coordinates having the same signs. Keep the common product of two signs, a random rotation, unit-scale nuisance, 128 input dimensions, noise SD 0.35 and 2,048 training cases. No clean signs, true switch sizes, rotations or intervention pairs enter fitting. The discrete prior and multiplicative form are deliberate. Use seeds 25101–25132 for this exploratory test. Pair each setting within seed. Include the same number of validation cases for all choices. Compare two independent approaches to estimating the direction.

1. Multiply by the rank-two estimate of the common sign and learn a two-level split on the resulting response direction, using the earlier diagonal subtraction.
2. Initialise from the mean difference between provisional positive and negative switch groups, using the sign of the product response. Compare the unmodified direction, a least-squares correction for input covariance and a bank of alternating projections. For each proposed number of binary features from two through eight, round the standardised projection to its nearest allowed sum and fit it back by least squares. Repeat eight times. Learn the response split and levels from training cases.

Score selection among the continuous alternatives, and selection from the same candidates plus the seven discrete projections. Use noisy validation MSE only. Compare paired test MSE, rare error, and recovery of changes on pairs. Report each setting, and pool widths within seed for an exploratory comparison of discrete and continuous cases. The central question is whether the extra projection helps beyond ordinary denoising when the discrete prior holds, and how much it costs when the prior fails. These tests are separate from the frozen neural comparisons.

## Result on 32 seeds

The learner used a rank-two signed quadratic to estimate the common product. Multiplication by the observed response turned a rare sign change into an ordinary shift in the mean. Call the centred training input matrix X. Start from the least-squares direction predicting the provisional switch. For each candidate k, let Q round to the nearest member of the set from −k to k spaced by two. Iterate

$$
p=Xw, \qquad w \leftarrow X^+ Q_k\!\left(\frac{\sqrt{k}\,p}{\operatorname{rms}(p)}\right).
$$

The back projection shares one solve across seven columns. It is equivalent in sample space to applying the projector onto the column space of X after each rounding. In the noiseless balanced case the actual sum of k signs is a fixed point. It belongs to that column space, its RMS is √k, and rounding leaves it unchanged. This establishes neither convergence from an arbitrary start nor uniqueness. No full sample-by-sample matrix needs to be built.

| Hidden switch | Test MSE before → after | Rare MSE before → after | Normalised change error before → after | Correct k selected |
|---|---:|---:|---:|---:|
| 3 signs | .105 → .048 | .333 → .057 | .131 → .044 | 29/32 |
| 4 signs | .125 → .016 | 1.281 → .069 | .367 → .025 | 32/32 |
| 5 signs | .104 → .102 | 2.495 → 2.332 | .673 → .638 | 3/32 |
| Gaussian magnitudes, pooled | .240 → .243 | 2.594 → 2.559 | .806 → .798 | — |

Each baseline selected among response multiplication, a group mean contrast and its least-squares correction. The expanded selector could also choose any of seven projected directions. It used 512 noisy validation labels. Choosing the right k means picking that candidate, which does not certify reconstruction of individual features. On four signs the 95% paired whole-seed bootstrap interval for MSE reduction was .102 to .116. On five it included zero. Pooled over the three widths in the continuous control, prediction error rose by .00264, interval .00131 to .00403. The Gaussian sign rule also makes the initial linear direction less informative. Both geometry and recoverability change.

[Code](bands.py) · [All predictions scored by arm](bands/scores.tsv) · [Means](bands/means.tsv) · [Paired contrasts](bands/contrasts.tsv)

## Independent check fixed after the first 32 seeds

The extra candidates slightly hurt average prediction with continuous inputs. Can the matrix itself tell us when to use them? Before inspecting the next seeds, fix the following diagnostic. For each final candidate project the unlabelled validation inputs, rescale using the training RMS, and compute the RMS distance to the nearest allowed value divided by the level spacing. Admit a candidate only below 0.10 spacings. Use noisy validation MSE for the final choice. The other three candidates remain available.

Use 48 fresh seeds, 26101 through 26148, and keep d = 128, the same rotation design and unit nuisance. Within each seed test k = 4 and 5 at 2,048 and 4,096 labelled examples. Compare binary, small deviations from binary (multiply signs by the absolute value of 1 plus 0.1 times a standard Gaussian, normalised to unit second moment), and Gaussian coordinates. Use n/4 noisy validation examples. The same prefixes, suffixes, labels and rotated directions are shared across geometries at a given width and n.

Preselect two paired tests of held-out MSE on binary data, the four-sign case at 2,048 and the harder five-sign case at 4,096. Compare the restricted choice against the three unprojected options. Use the two-sided paired sign-flip test with Holm across both tests. Report paired whole-seed bootstrap intervals. The continuous and jittered cases, the effect of the restriction itself and all remaining comparisons are diagnostic. This check concerns a particular family of gates. It is independent of the neural network experiment.

## Results of the independent check

[Protocol recorded before scoring](https://github.com/jutaipal/self-abstracting-networks/blob/3098a0c422cd88f54d23c19c942d802c975b9913/ideas/parallel/BANDS.md) · [Replication code](replicate.py) · [Scores](replication/scores.tsv) · [Means](replication/means.tsv) · [Contrasts](replication/contrasts.tsv)

| Fixed binary comparison | Test MSE before → checked | Rare MSE before → checked | Normalised change error before → checked | Test MSE wins / ties / losses |
|---|---:|---:|---:|---:|
| 4 signs, 2,048 examples | .1218 → .0213 | 1.235 → .113 | .370 → .048 | 44 / 4 / 0 |
| 5 signs, 4,096 examples | .0668 → .0190 | 1.640 → .466 | .440 → .122 | 36 / 12 / 0 |

The respective mean test MSE reductions were .1005 (95% paired bootstrap interval .0895 to .1102) and .0479 (.0397 to .0557). Both Holm-adjusted Monte Carlo p values were about .00002, the resolution limit here. The test uses 100,000 draws with a plus-one correction and assumes exchangeable signs under the null. Bootstrap intervals use 20,000 whole-seed draws and are unadjusted. These are two tests on fixed simulated designs. The study had 48 independent seeds, with other comparisons using the same seeds as diagnostics.

**The check is conservative.** At 2,048 examples and five signs, the checked method reverted to baseline on every seed. At 4,096 it selected the correct k on 36/48 seeds. The unrestricted choice had lower mean MSE than the checked choice in both planned comparisons (.0139 and .0073). It can work even if the final projection is slightly blurred. With 10% jitter, four signs and 2,048 cases, MSE was .1287 at baseline, .0314 unrestricted and .1088 checked. Across all 192 Gaussian settings the check always returned to the continuous alternatives. That avoids the small average loss from trying extra candidates but leaves a difficult continuous problem unsolved.

![Held-out score distributions at rounds zero through eight for binary and Gaussian switch coordinates](projection.png)

Each column shows 2,048 unseen cases with slight horizontal jitter. Training rounds the projections of training rows only. The plot shows the unrounded test score under the four-sign candidate for the first replication seed, with 2,048 training examples. The red cases are marked using scoring information only. The right panel tracks the same candidate even when the selector rejects it. [Recreate the figure](figure.py).

**Limits.** In these matched settings the unobserved gate reverses a common sign. The estimator is given the product form as a hypothesis and can propose evenly spaced discrete levels. These priors explain why the shortcut is possible. A dense orthogonal rotation hides the axes but preserves the linear geometry. There is no guarantee for arbitrary nonlinear encodings or other meanings of abstraction. The aggregate MSE for the rare switch is only one kind of generalisation. Even the correct number of levels can describe multiple distinct rules.
