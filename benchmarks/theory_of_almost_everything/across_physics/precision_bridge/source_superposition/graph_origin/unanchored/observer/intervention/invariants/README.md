# Which observables survive combining systems?

**Follow-up** · [Can urHASA recover additivity and the forward rule under noise?](noisy_mdl/README.md)

1 January 2027 · [Protocol](PROTOCOL.md) · [Data](out/train.tsv.gz) · [Frozen basis](out/basis.json.gz) · [Test scores](out/scores.tsv) · [Predictions](out/predictions.tsv.gz) · [Parent gas experiment](../README.md)

**In eight exact simulations the same relative mass weights emerged independently from the linear and quadratic conserved quantities.** This is a test of the compositional idea with an explicit linear-algebra search. The generators encode classical mechanics. The search received no masses, conservation targets, force law or names for momentum and energy. It was given velocity coordinates, stable type tags, before/after pairings and the requirement that contributions from individual particles add. No urHASA or Semantic Composer call is needed for the calculation.

## Why these abstractions are useful

For a disjoint union of particles, define a summary by summing the same per-type function over its members. Suppose any internal event replaces two particles' velocities and leaves their combined summary unchanged. By induction over events, the whole summary is unchanged, regardless of how many internal collisions took place. In a subsystem, only events crossing the boundary or interactions with unobserved degrees of freedom can then change it. This is an exact reduction for bookkeeping. Predicting subsequent exchanges can still require more state.

Composition specifies the test. The dynamics select the solutions. For example, if type i contributes a linear form with coefficient vector bᵢ, and one impact changes the velocities by −J/mᵢ and +J/mⱼ, invariance for every impulse J requires bᵢ/mᵢ = bⱼ/mⱼ. The edges AB and BC already fix a common vector for AC. This explains how relative masses become identifiable up to scale. If the collision graph is disconnected, independent scales survive. In a translation-invariant classical Lagrangian the symmetry argument for total momentum is [Noether's theorem](https://www.damtp.cam.ac.uk/user/tong/dynamics/dynhtml/S2.html). The corresponding elastic collision invariants are a standard result in [kinetic theory](https://www.dam.brown.edu/people/menon/publications/notes/uc-notes.pdf). Compression alone does not entail those symmetries.

## Search and held-out prediction

[Generate](generate.py) three types A, B, C. The first mass vector is (1, 2, 5). Seven more are log-uniform with independent seeds. Each primary training block has 256 AB and 256 BC impacts, Gaussian incoming velocities and reflection of the relative normal component. Seeds 76101–76108. The controls reuse those incoming pairs when appropriate. No AC events enter the fit.

[Learn](learn.py) from the changes of all 34 monomials of degrees one through four per type, 102 columns in total. Constants are excluded since the type counts are fixed. Compute the right null space of the normalized matrix using relative threshold 10⁻¹⁰. Repeat for individual degrees. Arrange coefficients across the three types, flattening the feature and basis indices. A rank-one matrix means every function in the space uses the same relative type weights. Normalize the first weight to one. The basis coordinates and units are arbitrary. No orthogonal direction is privileged.

[Audit](audit.py) identifies the learned space by comparing its projector against the span of the three components of Σ mᵢvᵢ and the single kinetic term Σ mᵢ|vᵢ|²/2. Maximum projector error 2.22 × 10⁻¹⁵ or less. Maximum relative mass error across linear, quadratic and joint fits was 1.56 × 10⁻¹⁵ or less. No extra cubic or quartic invariants appeared in this finite search.

Freeze the basis, change the incident velocity distribution and redraw the relative direction in the centre-of-mass frame. Seeds 76201–76208 yield 2,048 AC trials across eight mass systems. Given both incoming velocities and **A's observed exit velocity**, predict C's exit as v′C = vC + (wA/wC)(vA − v′A). This does not predict the random scattering angle. The use of the observed exit is common to all baselines.

| Prediction on AC | Pooled per-component RMSE |
|---|---:|
| Equal weights | 1.960 |
| Linear regression on the three observed velocities and additive type indicators | 0.994 |
| Learned linear conserved weights | 9.44 × 10⁻¹⁶ |

The regression is a simple comparator with no interactions between velocities and species. A regression explicitly supplied with transitive ratios could also transfer. Maximum reverse prediction error was 6.0 × 10⁻¹⁵ or less. These results test recovery from exact data within the assumed family, not a new empirical confirmation of mechanics.

## Falsification and a failed control

- Inelastic normal restitution 0.55 preserved three linear components. Translational kinetic energy ceased to be invariant. Internal energy is outside this simulator.
- Shuffling outgoing pairs together within AB or BC gave zero nonconstant invariants in all eight runs. Independent Gaussian sensor errors of standard deviation 0.001 also gave zero at the fixed exact threshold. The current criterion fails on noisy data.
- In same-type-only collisions the primary normalization found only three quadratic invariants. Each linear change column contained only floating-point noise, which scaling by its own norm amplified. An independent [input-amplitude normalization](out/scaling.tsv) recovered nine linear and three quadratic directions in each run. Each type can then have independent coefficients. Both normalizations agree for the mixed elastic and inelastic data.

**Goal** — identify robust conserved summaries from incomplete observations. **Where I stopped** — exact pairing, additivity, type labels and polynomial functions are supplied. **Clues toward a solution** — the linear and quadratic fits give independent checks on relative mass. **Likely unlock** — calibrate sensor error independently and estimate stable invariant subspaces with held-out predictions. **Smallest discriminating experiment** — hide type labels in a noisy mixed-species dataset and test whether the same weights transfer to new pairs before assigning physical names.

## Reproduce

Run in this directory on Python 3.12.16 and NumPy 2.3.5. [Replay](replay.sh) verifies input files, runs in a temporary directory with one BLAS thread, compares the complete fitted basis before scoring and checks every output byte. Numerical decompositions may vary across BLAS builds.

    nohup bash replay.sh > replay.log 2>&1 && tail -n 4 replay.log
