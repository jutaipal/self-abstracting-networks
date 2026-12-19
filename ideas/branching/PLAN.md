# Can a second feature repair the first?

Fixed before inspecting any outcomes on these seeds. The earlier [RTX 3060 experiment](../parallel/rtx3060/README.md) suggested that subtracting a common rule can expose a hidden switch. In high nuisance, an incorrect first direction often damaged the second search. This test asks whether several first directions or a later revision help.

## Design

Use 100 complete paired seeds, 31101–31200. Set aside a separate smoke seed. Each seed crosses nuisance SD .45 and 1 with eight families.

- Independent and nested additive exceptions are the primary comparison, weighted equally.
- A familiar multiplicative sign switch is a positive control.
- A new overlapping rule with context-dependent exceptions, a switch with Gaussian input magnitudes, and a smooth response with a rare contextual change assess transfer.
- Shuffle training and validation labels within the four parent sign combinations on the independent problem, scoring against the intact clean test function. A separate pure-noise task scores against zero.

Use 2,048 training cases, 512 validation cases, 2,048 clean test cases and 512 pairs differing only in the last switch sign. Keep full latent sign states disjoint. Stratify the first eight signs across splits. Shared subpatterns, orientation and nuisance distribution make this interpolation on unseen states. Each case has 16 latent features plus 112 Gaussian nuisances, orthogonally mixed. Measurement noise SD is .35 for signal families. The learner sees training and validation responses only. No method sees a family identifier, a latent axis, group membership or an intervention label. The two controls are diagnostic. Do not interpret apparent clean structure under a shuffled control as mechanism recovery.

## Matched search

Every strategy gets three rounds of 28 proposed axes. Each round applies eight alternating projections for four signals at seven candidate widths (two to eight signs). A shared initial bank and a common quadratic sign estimate count towards each strategy's budget. All methods use the same categorical readout and validation selection, may retain earlier predictions, and can stop at one axis. The one-round baseline and constant prediction are descriptive controls.

1. Parallel fixes the best first projection and looks for complementary projections in the original response.
2. Recursive fixes the same first projection and searches deviations from its fitted mean.
3. Branching keeps one first projection per source and distributes the same four searches among those four roots. It tries a second set of child proposals with these roots fixed.
4. Reversible shares the first two rounds with branching, then keeps each best child and revises its parent from the child's residual.

This matches the number of proposed axes, rounds, table fits and labels. Parallel uses raw signals and the other approaches use residuals. Proposal breadth trades off against refinements per root. Timings include shared computation and do not establish equal FLOPs or latency. Save winning round, source, widths, errors, intervention responses and per-cell time.

## Decisions

For each seed average the two primary families within each nuisance level. Compare branching against parallel and recursive, reversible against branching, and recursive against parallel. Positive reduction means reference minus candidate. On high nuisance MSE use two-sided paired sign flips (100,000 draws, exchangeable signs under the null) with Holm correction over all four tests. Report paired percentile intervals from 20,000 whole-seed bootstrap draws.

Count a win only with positive high-nuisance MSE reduction, adjusted p below .05, an upper bound on high-nuisance rare MSE worsening below .05 and an upper bound on low-nuisance MSE worsening below .01. Use one-sided Bonferroni bounds across eight guard checks. These margins are design choices on this response scale. Report families separately, including failures. Treat all other results as exploratory. No decisions or interim scores from incomplete panels. A compute limit pauses the study, leaving the sample size unchanged.
