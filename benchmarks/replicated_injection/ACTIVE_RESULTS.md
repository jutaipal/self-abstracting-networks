# Buying one informative label

On the three-state interior-edit challenge the predeclared policy bought **one scalar label** and obtained .001234 mean squared error. A full randomly relabelled graph of 24 observations gave .002025. The paired reduction was .000791 (95% bootstrap interval .000404–.001212 over 128 fresh panels). This is a 39% reduction in error under the tested information model. Screening 288 unlabelled candidates and using an independent 288-node reference pool costs computation. The random 24 nodes also share a graph. This comparison is not an estimate of a universal reduction in experimental cost.

| Context | No update | One random label | One chosen label | Four chosen labels | Random graph, 24 labels |
|---|---:|---:|---:|---:|---:|
| Interior | .005832 | .002981 | .001234 | .000458 | .002025 |
| After square | .012497 | .012044 | .001308 | .000290 | .003079 |
| Before averaging | .000795 | .000709 | .000363 | .000267 | .000631 |
| Changed target feature | .005578 | .003633 | .002717 | .001902 | .003236 |

**The sophisticated adviser did not beat simple disagreement.** Selecting the highest predictive variance cost just .001233 MSE on the interior test. The expected-gain minus variance contrast was +0.00000064 (interval −.000127 to +.000146). For this setting I would use the cheaper three-state variance rule. The two-state gain policy, which assumes the feature must be active, had .005059 MSE on truly inactive targets versus .001167 with the inactive state. Rolling back is exact on those targets if their inactivity is known.

The interior catastrophic rate dropped from .493% with a random graph to .275% with one chosen label. Mean severity among panels with errors above .30 fell from .413 to .386. Under feature drift the one-label error more than doubled relative to the matched interior condition. The alternatives in this challenge are correlated mask products. This is a limited misspecification test.

One prediction and one state posterior are generated after each request for a label, without access to other outcomes. All three worlds are scored in pairs using the same node noise. The macro, gates and alternatives remain frozen. This is a test of reusing a learned computation and resolving a small latent state, not learning an arbitrary function from one label. Prices, noisy contexts, choice of assay and adaptive continuation cost are unmodelled.

The raw score file also records node IDs, fitted gates, posterior probabilities and per-state catastrophes. The complete run took 112 s. See [ACTIVE_PROTOCOL.md](ACTIVE_PROTOCOL.md) for the commitments, controls and update rule. The estimator follows the Bayesian experimental design and expected error reduction traditions listed in the branch guide.
