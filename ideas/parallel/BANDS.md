# A second route to the rare switch

## Before testing

The first follow-up recovers a direction from the response multiplied by a provisional common rule. Its performance falls when nuisance coordinates have the same variance as useful ones. Test a different route on fresh seeds. A sum of independent binary features takes evenly spaced values. Can the entire input matrix constrain a noisy estimate of that sum, even on cases that never activate the exception?

Fix a sign rule with three, four or five switch coordinates. Compare hidden signs with continuous Gaussian switch coordinates having the same signs. Keep the common product of two signs, a random rotation, unit-scale nuisance, 128 input dimensions, noise SD 0.35 and 2,048 training cases. No clean signs, true switch sizes, rotations or intervention pairs enter fitting. The discrete prior and multiplicative form are deliberate. Use seeds 25101–25132 for this exploratory test. Pair each setting within seed. Include the same number of validation cases for all choices. Compare two independent approaches to estimating the direction.

1. Multiply by the rank-two estimate of the common sign and learn a two-level split on the resulting response direction, using the earlier diagonal subtraction.
2. Initialise from the mean difference between provisional positive and negative switch groups, using the sign of the product response. Compare the unmodified direction, a least-squares correction for input covariance and a bank of alternating projections. For each proposed number of binary features from two through eight, round the standardised projection to its nearest allowed sum and fit it back by least squares. Repeat eight times. Learn the response split and levels from training cases.

Score selection among the continuous alternatives, and selection from the same candidates plus the seven discrete projections. Use noisy validation MSE only. Compare paired test MSE, rare error, and recovery of changes on pairs. Report each setting, and pool widths within seed for an exploratory comparison of discrete and continuous cases. The central question is whether the extra projection helps beyond ordinary denoising when the discrete prior holds, and how much it costs when the prior fails. These tests are separate from the frozen neural comparisons.
