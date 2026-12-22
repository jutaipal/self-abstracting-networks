# Activation-state memory and reversible graph surgery

## Objective
Increase sensitivity to rare genuine mechanisms through abstraction while retaining particular predictive information. Separate permission to accumulate evidence from permission to influence predictions.

## Memory architecture
Use existing neurons as the vocabulary at multiple abstraction levels. Maintain transient node and edge evidence, independent recurrence counts, and persistent structural weights. Decay transient evidence as representations drift; transport or invalidate it after structural changes. Established rules persist until independently supported counterexamples justify revision. A first hit nominates a hypothesis, a second independent hit supports it; activation requires calibrated verification and remains reversible.

## Activation-state lattice
For a neuron with incoming edges indexed by I, each subset S of I defines a possible active-edge configuration. Order subsets by inclusion; the Hasse diagram connects states differing by one edge. Distinguish inclusive conjunctions (all edges in S active) from exact configurations (all other edges inactive). A general rule can hold across configurations while a particular combination violates it. Node and edge marginals alone cannot resolve all interactions. For continuous activations, define and validate an activity or contribution encoding; cancellation and inhibition require care.

## Matrix implementation
For batch activation-state matrix X and local signed residual r, update pairwise evidence M <- lambda M + X^T diag(r) X. For binary X, the diagonal is singleton evidence; off-diagonals are inclusive pair evidence. Maintain exposure and variance estimates, e.g. D <- lambda^2 D + (X^2)^T diag(r^2) (X^2), with dependence-aware calibration. Node evidence uses the corresponding local residual; edge evidence can additionally use presynaptic activations times postsynaptic residuals. These statistics are nominations, not independent-hit counts. Track independent observation origins and direction of effect separately. Do not count evidence propagated across levels as new observations.

Conditional residual subtraction or regression against accepted lower-order features distinguishes incremental predictive effects. Mobius inversion is exact for a complete subset-indexed function under its corresponding zeta transform, not automatically for raw residual sums with unequal exposures. Preserve original evidence and allow upward consolidation and downward specialisation. Allocate higher-order conjunctions sparsely and extend using matrix products of candidate conjunction columns and edge columns. Include occasional exploratory higher-order nominations: pure parity interactions can have zero lower-order marginal evidence. Avoid enumerating the full exponential lattice.

## Graph surgery
Start with aggressive generalisation; when recurrent conditional errors survive verification, add a gated residual correction or split a neuron by activation context. Preserve the old function outside the supported context, and retain a reversible record of the edit. Test actual predictive improvement before accepting. Avoid assuming layer depth uniquely determines abstraction level.

## Next experiment
Compare node-only, edge-only, pairwise, recursive extension and exhaustive small-order oracle; include ridge and sparse regression on matched features and conventional optimisation. Test overlapping interactions, isolated parity interactions, rare states, correlated inputs, drift, and actual neuronal splitting. Use independent discovery/confirmation/test origins, dependence-preserving null permutations, calibrated thresholds across decay rates, fixed seeds and repeatability checks. Report sensitivity, specificity, feature retention, catastrophic error rate, prediction error and computation/memory costs. Preserve raw results. Prior pilot summaries are exploratory and require independent reproduction before being treated as established findings.
