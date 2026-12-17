# Amortised abstraction: numerical illustration

Run node simulate.js. Source committed before execution b621574.
The exact JS experiment function was executed in the tool runtime;
the standalone Node wrapper was not separately executed. Aggregate
results in results.json, 3000 trials per condition/size (36,000 trials).

Eight contexts; the fixed candidate predicts a=sqrt(1.5) in any
selected context and zero otherwise. Independent confirmation means
have variance 1/n per context. Objective is the sum of context mean
squared losses plus structural cost 3+|A| for any nonempty active
subset A (lambda=1). The scale is sum rather than mean across contexts,
so the paired noise SD is 2*a*sqrt(|A|/n). All 256 predictors are fixed
before confirmation. The code is uniform ell=log(256); the pairwise
bound uses 2*ell and alpha=.05. The fixed-full comparison is a single
predeclared edit with a two-sided Gaussian Chernoff threshold.

Shared scenario theta=a: per-context net gain .5, all eight gain 1,
every nonempty subset of size <=5 has negative gain. Subcritical:
theta=(1.25+a*a)/(2*a), so the best nonempty bundle has negative
gain; null: theta=0. The latter two do not require rejection of all
nonzero biological signals, just rejection of harmful penalised edits.

| n per context | local <=5 accepted | naive full search accepted | simultaneous-certified search accepted | predeclared full bundle certified |
|---:|---:|---:|---:|---:|
|100|.646|.935|0|.0957|
|400|.2407|.9983|.0057|.5687|
|1600|.0027|1|.6553|.9997|
|6400|0|1|1|1|

Shared scenario: every local acceptance is harmful (population gain
negative). Naive full search at n=100 accepts harmful edits in .0077
of trials. Subcritical scenario at n=100: naive full search accepts
harmful edits in .093 of trials, local .0147; neither certified method
accepts any in 3000 trials at any size. Pure-null scenario: no harmful
acceptances by any method at these sample sizes. Zero observed events
does not prove zero probability. Simultaneous certification is
conservative and delays genuine edits at low n. The more powerful
predeclared bundle illustrates the value of discovering a compact
proposal before confirmation. It is not an equal-flexibility
comparison: it cannot choose other subsets. No learned templates,
raw sequence data, neural optimization, or successive edits in this
simulation. The exact objective barrier is analytical, not inferred
from the experiment. The experiment illustrates a tradeoff, not an
improvement over group regularization or joint model selection.
