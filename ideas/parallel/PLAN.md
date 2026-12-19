# Matrix alternatives and replication plan

Freeze this comparison before scoring. A short update rule is a design preference. We make no inference about how evolution arrived at a circuit. Run several expensive transformations on the same network and ask what survives on fresh data.

## The arms

Start three networks on the same noisy cases. A and B have independent initial weights. R is A in randomly rotated input coordinates with a compensating change to its input weights, exactly preserving its initial function. Use Adam in each coordinate system. Compare A, the means of A and B or A and R, and averaging A and R weights after returning to the same coordinates. Include longer ordinary training.

At the end of warm-up build four kinds of input directions. Use the covariance of inputs, response-weighted first moments of inputs with the network output and its square, a response-weighted second moment of inputs, or a combination of the two response matrices. Compare teacher output, direct noisy labels, and agreement across A and B. No paired changes, true groups, clean targets or latent axes enter a transform.

After each pair of training blocks, shrink first-layer weights orthogonal to the chosen span by half. Compare unstructured shrinkage, random directions, a single final contraction, and an optional half rewind of the movement of all parameters over the two blocks before contraction. For the combined arm use the A–B agreement span and rewind. This implements a damped two-forward, one-back schedule. Also compare a quadratic readout on the discovered directions, and a convex combination of that readout and the combined network fitted on noisy validation targets. Compare against combining the conventional ensemble with a direct-label quadratic using the same validation budget.

## Endpoints and controls

The core suite crosses nested, independent, pure interaction and mixed smooth rules with low and high identity noise. All inputs have a random orthogonal mixing of the latent and nuisance coordinates. Training, validation and test use fresh states. Test ordinary prediction MSE, rare-event MSE, and recovery of the sign and magnitude of the change under paired counterfactual interventions. The intervened pairs are generated exclusively for scoring. A large fraction of common cases can hide a missing rare effect. Report the mean squared error in the change divided by the mean squared true change. One means the error of predicting no change. Score the common cases separately too.

The testbed has disjoint seed ranges for smoke checks, a small CPU pilot, GPU discovery and GPU confirmation. The large runs use larger networks and sample sizes. Reserve two additional rule families for transfer checks in confirmation. The source and budgets stay fixed across discovery and confirmation. Use an independent seed as the replicate, average the eight core cells within seed, and never count training steps, models, examples or interventions as replicates. Include only complete seed panels in aggregate comparisons. Keep unfinished cells for resumption.

## Decisions

The small pilot and discovery are exploratory. Confirmation uses 80 complete paired seed panels. Preselect the following four contrasts on test MSE, with lower error better.

1. Randomly rotated pair against independent pair.
2. Alternating A–B agreement contraction against ordinary A.
3. Agreement contraction with rewind against agreement contraction alone.
4. Combined network and quadratic, with validation blending, against the validation blend of independent pair and label-derived quadratic.

Use a two-sided paired sign-flip randomisation test of the mean difference, assuming exchangeable signs under the null. Correct these four tests by Holm at 0.05. Also report whole-seed paired bootstrap intervals for all metrics. Require a positive reduction, multiplicity-adjusted significance and a one-sided simultaneous upper bound below 0.05 for worsening in normalised intervention error before calling a primary comparison a success. Use Bonferroni across the four safety checks. Treat the margin as an experimental choice. All other comparisons and the two transfer families are descriptive. Do not make a confirmation decision until the whole fixed panel is complete. A run stopped for time can be continued.

This design tests predictive mechanisms and transfer. Different variants have different fitting, memory and inference costs. Count and report the network copies and extra information used. No speed advantage follows from lower prediction error.
