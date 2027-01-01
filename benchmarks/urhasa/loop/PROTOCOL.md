# Fixed graph, revised operations · 1 January 2027

OpenAI Codex (GPT-6, reasoning setting unavailable). SAN research branch
urHASA-training-loop based on urHASA-quantity-operation at 7dc34b3.
Frozen before model fitting. Small synthetic feasibility study.

> but does urH-ASA and SC make graph more powerful, or does it need to be used to reformat or build a larger graph? and can urH-ASA and SC be incorporated directly to the training loop, perhaps with the hypersphere / oval noise subtraction?

> OK, try this

> will this now one shot learn if the related abstraction is there, so red plenty stuff helping fast abstraction?

## Fixed-size revision

Keep four trainable products of three affine projections plus an affine skip.
All projections, mixing weights and the skip participate in gradient updates.
No dimensions, branches or external predictors are added at inference.
Between gradient phases use the real SemanticComposer numeric API to propose
supports from out-of-sample residuals. Include stored operations as possible
inputs on later rounds. Fit anonymous Boolean responses for proposed supports
and use UrHASA to synthesise expressions executable by the fixed graph.
Initialise existing slots, retain gradients, compare with an unedited checkpoint
on fresh confirmation cases and roll back failed edits. Charge support and
search cost in bits. Use a separate discovery, evidence and confirmation batch
per edit round. Subsequent gradient training sees those same examples across
arms. Never reuse the test data as a revision score.

Compare ordinary training, extra gradient steps, unfiltered revisions,
spherical and regularised full covariance noise gates, no reuse and a direct
product compiler without the learned writer. Include a random support control
and a label shuffle within noise strata. Estimate uncertainty of functional
residual contributions from independent examples on the evidence split.
Measure every method at equal deployed size and report extra search cost.
A finite-state search with supplied Boolean primitives tests reuse and
compilation. It cannot establish primitive-free discovery.

Use eight paired seeds 73101–73108. Randomise input coordinates. A masked
problem has two pair interactions with weaker nested interactions, two
additive terms, noisy proxies and heteroscedastic noise. Hold out distinct
inputs, shift proxy correlation and noise prevalence at test. Primary contrast
is mean paired difference of clean shifted-test RMSE, full oval versus ordinary
training, two-sided exact paired randomisation over seeds. Include independent
dense mismatch and pure shuffle controls. Track mechanism recovery, rare and
tail errors, calibration, residuals and graph utilisation. Use the same seed
for an exact replay. All secondary contrasts exploratory.

## One-example transfer

Retain only route abstractions accepted on source tasks. Freeze the source
before any target example. Use independent tasks with hidden polarity. Split
source-derived calibration tasks from target tasks and fit Red Plenty weights
on calibration tasks only. No fitting the mixer on one target label.
With exactly one target label compare (i) a designated related route with
unknown sign, (ii) unidentified family member, (iii) shuffled dictionary,
(iv) empty library and (v) unrelated targets. Report clean and noisy support
separately, ambiguity, failures and accuracy on new queries. Track both
conditional performance when a rule exists and unconditional coverage.
Compare direct reuse without prior mixing. Include a few-shot curve and
distinguish selection from learning a new rule. No claims about large language
models, biological transfer or universal one-shot learning.

## Implementation lock

Smoke seed 70001 used only to exercise train paths, excluded from scoring.
Use 20 features, four 3-rail slots and 277 parameters. Each method receives
the same chronological training data. Warm at 256 examples. Each round
gets 1,024 proposal, 384 noise-estimation and 512 confirmation examples,
all fresh, before 30 further full-batch AdamW updates. Two rounds,
20 warm steps, or twice the steps for the longer comparator. Reuse
a stored pair as an input for a possible three-way term. Hold a slot's
route in an external training dictionary after acceptance. Weights can
move freely unless testing the frozen-rail ablation. Proposal budgets
are two replacements per round. The confirmation batch assesses the
whole bundle once. Costs are heuristic, not a formal MDL code. The
nonlinear model has enough capacity to encode the generator already.

For residual-times-feature projections estimate covariance of the mean
on the evidence split, including the original input directions as
nuisance coordinates. Use the inverse of an 80% empirical, 20% isotropic
mixture or 100% isotropic. Subtract the 95th percentile maximum from
255 centred wild-sign draws. This is a support gate. It does not shrink
network weights. The unfiltered arm bypasses that gate. Frozen weights,
memory, times, training loss and projection gradients are recorded.
No multi-replica training in this pilot. The uncertainty estimate measures
variation over cases conditional on the current graph.
