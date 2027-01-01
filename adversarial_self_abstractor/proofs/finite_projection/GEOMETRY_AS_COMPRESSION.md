# Geometry as compression and the number of physical theories

Research direction · 2027-01-01 · companion to [Oblique projections](OBLIQUE_PROJECTIONS.md)

## A finite hypothesis for SAN

**Hypothesis.** A learner given relations alone may recover a useful geometry because coordinates and a short local rule can replace a long list of relations. A second compression can occur if a common dynamics explains changes in those relations. Test the two savings separately. The actual dimensionality of our universe is a motivation for the question. This hypothesis supplies no evidence that nature optimizes a code length.

For 4,096 labeled vertices, storing all possible undirected, loop-free edge indicators takes 4,096 × 4,095 / 2 = 8,386,560 bits. An open 16 × 16 × 16 grid with nearest-neighbor edges has 3 × 15 × 16² = 11,520 edges. The side length, dimension, boundary condition, numbering convention and adjacency rule reconstruct it in canonical order. A permutation back to arbitrary observed labels costs at most 4,096 × 12 = 49,152 extra bits by listing the original label of each site. The dense bit count is a reference encoding. A fair comparison includes a sparse edge list (276,480 payload bits at 24 bits per edge), compressed sparse graphs and competing nongeometric programs. Structured adjacency can coexist with arbitrary, expensive state values at the vertices.

The same vertex count admits a 4,096-site line, a 64 × 64 square, a 16³ cube or an 8⁴ grid. The number of points alone does not determine dimension. For a regular d-dimensional box, halving side resolution in each direction multiplies the number of cells by 2^d. The cost to address a cell grows by d bits. Use several finite resolutions and report the range over which this scaling holds. This calculation concerns location within a box. It does not measure the complexity of a dynamical law. For physical context see S. Carlip, [Dimension and Dimensional Reduction in Quantum Gravity](https://arxiv.org/abs/1904.04379). For prior work on geometric models of networks see D. Krioukov et al., [Hyperbolic Geometry of Complex Networks](https://arxiv.org/abs/1006.5169).

### A falsifiable pilot for a future experiment

Give each method the same relabeled training graph or observations. Hide the coordinates, numbering convention and dimension. Charge for geometry, coordinate assignments, boundary conditions, rules, routing between regimes, the decoder if it changes, and residuals. Use a common tolerance and explicit limits for memory and work. Keep separate scores for the adjacency, the initial state and the dynamics. Measure prediction on held-out relations and new independently generated graphs of unfamiliar sizes. Distinguish recovering a latent dimension from fitting a convenient embedding. Include degree-preserving rewiring, random vertex labels, missing and extra edges, mixtures of intrinsic dimensions and nongeometric graphs. Admit a nongeometric winner. Check whether geometry still saves bits against strong sparse and program baselines and predicts unseen data. This experiment has not been run.

## What can the present universe tell us?

I interpret the two descriptions as general relativity and quantum theory, particularly quantum field theory. Calling the pair incoherent across their entire domains overstates the tension. Gravity admits a predictive low-energy quantum effective field theory. What remains open is a complete empirically established description across regimes where quantum gravity matters. See J. F. Donoghue, [General relativity as an effective field theory](https://arxiv.org/abs/gr-qc/9405057) and [Quantum gravity as a low energy effective field theory](https://www.scholarpedia.org/article/Quantum_gravity_as_a_low_energy_effective_field_theory), and the Max Planck Institute for Gravitational Physics, [Relativity and the Quantum](https://www.einstein-online.info/en/conclusion-quantum/).

**Counting presentations is ambiguous.** A finite theory can be split into modules or packaged into a single conjunction. A dispatcher can call two existing solvers and thereby make a single executable without explaining why their predictions are related. Such changes can leave the observable predictions, dimension and system size unchanged. Neither the three spatial dimensions nor the use of two descriptions by physicists determines the number of irreducible physical principles.

A probability for a module count requires explicit, distinguishable hypotheses, a prior and a likelihood. If two candidates have identical likelihood for the available evidence, their posterior odds equal their prior odds. If the only evidence supplied is the dimensionality and the coexistence of two descriptions, simply specifying those numbers does not supply a likelihood. Preferring small total descriptions is a modeling choice. It need not favor fewer modules.

## When could two laws describe the same dynamics?

Here is a narrower deterministic test with a precise answer. Let a and b be two observations of a system. Fix **independently** the nonempty relation R of physically admissible pairs. Let f and g be exact updates for the two observations with a shared notion of a step. Require that the underlying states realize exactly R and that each observed update is correct at every step.

> A common deterministic evolution exists, even allowing additional hidden variables, exactly when every pair (a,b) in R has (f(a),g(b)) in R.

Necessity follows by taking a realizing state, evolving it once and observing the pair again. For sufficiency take the admissible pairs themselves as states and apply both updates. [CompatibleViews.lean](CompatibleViews.lean) checks both directions and two limiting cases. [Verification log](CompatibleViews-verification.txt).

- When every pair is allowed, a common evolution always exists by direct product. This construction pays for both laws and establishes no explanatory compression.
- When both descriptions measure the very same full state and R is equality, the update laws must agree everywhere on it. If the same observable must match predictions p and q to absolute errors e and h, the accepted intervals overlap exactly when |p−q| ≤ e+h. A larger discrepancy forces revision of the supplied assumptions, calibration or error bounds. Adding another axiom set cannot make disjoint intervals overlap.

The theorem assumes autonomous deterministic updates. It neither formalizes quantum mechanics nor tests quantum gravity. It demonstrates why empirical constraints on joint observations matter more than the number of written theories.

**Research target.** Compare a common generator plus the maps to both observations against two separately encoded theories with the necessary interface and consistency constraints. A common generator is substantively interesting if it pays for those maps, reduces total description cost and makes successful predictions about the overlap that were not built into the fit. Count regimes only relative to a declared language, resource budget, tolerance and task family.

No empirical study or claim of novelty is made. The Lean proof uses only the prelude. To reproduce it with Lean 4.37.1 run `nohup lean -j1 -DwarningAsError=true CompatibleViews.lean >CompatibleViews.log 2>&1`. The physical discussion and coding estimates are separate from the machine-checked result.
