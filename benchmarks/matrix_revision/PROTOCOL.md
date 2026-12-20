# Distinguishing revision from discovery

20 December 2026. Exploratory design recorded before running the benchmark.

## Question

When a large feature is slightly wrong, does training spend another, initially
distinct feature on its correction? Can we keep the predictive contribution
of weaker features while still letting the strong feature improve? Can a
matrix computation tell when a new feature is worth adding?

Start with distinct feature scores, as provided by Autoseed. Hold onto
their identities. Shared responses are allowed. In particular two real
features can act on the same examples and should not be forced orthogonal.
The same procedure should accept features from another learner.

## Pilot

Use Gaussian score matrices with a known nonlinear teacher and several
output contexts. Give all informed models the same imperfect anchors.
Vary alignment of the weak and strong output profiles, include an omitted
feature and a complete dictionary, and stress the method with accurate
and badly misspecified priors. Use disjoint fitting, selection and test
rows. Use seeds 501–510 paired across models. Permute entire response
rows on the fitting split as a negative control. The test set never
decides on edits. No model gets the hidden feature identities for fitting.

Compare frozen features, unrestricted joint adaptation, a common movement
limit, and a limit based on distance to each anchor's nearest neighbour.
Separate the effect of the update rule from that of the constraint.
Allow one reversible addition from a common candidate bank. Compare
screening on current residuals with screening after accounting for local
revisions. Record when no change is selected.

Report held-out error against the known mean, recovery of the weak
feature's functional effect, drift towards the dominant anchor, and
selection of additions, including false additions. Compare paired seeds.
A retained feature label alone is insufficient. A useful method must
improve prediction or functional recovery beyond well-fitted fixed-width
controls. If unrestricted fitting already preserves the weak signal or
a uniform constraint ties the adaptive one, report that. These tests do
not demonstrate TF binding, biological mechanism recovery, or brain function.

## Development note before seeds 501–510

The code smoke test on seed 490 showed little drift with an isolated,
representable dominant feature. Added a stress case with a second,
unmodelled large component close to the first, and a plausible candidate
for that component. This is a deliberately favourable candidate set.
Added a free-update expansion control. Permute the selection rows
independently too in the negative control. Keep seed 490 out of summaries.
Use 768 independent observations per split, three contexts, 12 update
attempts per fit, and one expansion trial. Hyperparameters are exploratory.
