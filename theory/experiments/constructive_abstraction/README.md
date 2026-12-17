# Constructive abstraction: anchor proposals versus exact subset oracle

17 December 2026. Run node simulate.js. Source committed before
execution at 0407a88; the exact experiment function executed in the
tool runtime, standalone Node wrapper not separately rerun.
320 condition-seed cases, 80 per condition, RNG seed 26017, plus a
deterministic failure example. Full generated vectors, oracle
purity, bound, and method gains saved in results.json; summary.json
aggregates results. No raw neural data or measurement noise in this
test: vectors are supplied exact population residual coefficients.

## Design

12 contexts, 2D residual vectors, lambda=1 per use and setup cost
4 for one new direction. Coherent: eight nearly collinear vectors
and four orthogonal distractors. Overlapping: two groups of five
plus two intermediate directions (not a full multirule inference
benchmark). Diffuse: random orientations and amplitudes. No-gain:
all individual squared norms below 1. See source for distributions.
Oracle enumerates 4095 nonempty subsets plus empty option, using
the closed-form 2x2 top eigenvalue; floating-point tolerance
1e-7 for exact score agreement. Anchor scores all 12 normalized
residual directions; refine best anchor with up to eight
membership/eigenvector updates; multistart refines every anchor;
global spectral uses top eigenvector of all contexts before selecting
positive-gain uses. All use the same structural cost.

## Results

Population optimal objective gain after setup cost (mean):

| Condition | Anchor | Refine best | Refine all | Global spectral | Exhaustive oracle |
|---|---:|---:|---:|---:|---:|
| Coherent | 2.13627 | 2.13994 | 2.13994 | 2.11441 | 2.13994 |
| Overlapping | 2.53762 | 2.58193 | 2.58595 | .95515 | 2.58595 |
| Diffuse | 1.34050 | 1.37944 | 1.38528 | 1.11293 | 1.38695 |
| No gain | 0 | 0 | 0 | 0 | 0 |

Refine-all matches the oracle pre-setup score to tolerance in
80/80 coherent, 80/80 overlapping and 76/80 diffuse cases.
Refine-best exact counts 80,72,64. Oracle positive gain in 80,80,70
cases respectively; global spectral 80,58,60; anchor 80,80,69;
both refinement variants 80,80,70. All 320 anchor inequalities
checked numerically against the enumerated oracle (not a proof).
Mean oracle bundle spectral purity .993,.901,.877; mean actual
anchor score gap .00367,.04832,.04988, far below theoretical
bounds .10265,1.32283,1.51044. No-gain control is deliberately easy.

## Explicit failure of unrefined anchor search

Six equal-length vectors (norm sqrt(2)), three at -20 degrees,
three at +20 degrees. The best anchor has F=3.520945, below
setup cost 4. The exhaustive oracle F=4.596267, gains .596267.
Refining the anchor reaches the oracle. This is a counterexample
to universal exactness of anchor search; the theorem is an additive
purity-dependent bound, not a guarantee of finding every positive
gain. Refinement is not guaranteed globally optimal either.

## Interpretation

A modest candidate list can propose a collectively beneficial
rule that requires a coordinated activation; global spectral
averaging can be distracted by other rules. Refinement of the
local support is useful in this constructed setting. Exhaustive
oracle has 4095 subsets, anchor has 12 directions; refinement may
perform additional eigenvector computations. No measured runtime
speedup or high-dimensional complexity result beyond analytical
initial O(d J^2) proposal cost. A 2D oracle can also be solved
more efficiently than exhaustive subsets by angular sweep; we
do not claim an exponential computational separation from the
best conventional solver. This is ordinary alternating sparse
rank-one fitting, not superiority over state-of-the-art sparse PCA.
No independent statistical confirmation, fitted endpoint risk,
multiple sequential overlapping rules, or real-data experiment
in this simulation. Next test noisy high-dimensional residual
estimates, learned direction cost and joint multirule fitting.
