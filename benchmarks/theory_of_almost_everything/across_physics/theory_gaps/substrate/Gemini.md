# What the finite universe simulator actually predicts

2 January 2027 · [Simulator and fits](https://github.com/jutaipal/self-abstracting-networks/commit/1f673a13ef6d6578420648e3248ead5aff96f7f9) · [Experimental proposals](https://github.com/jutaipal/self-abstracting-networks/commit/3cc2a306a9182c69523a5eb11efb5e6e822738cd) · [Independent audit plan](AuditPlan.md) · [Observer experiment](README.md) · [Later nesting and Dirac checks](Nesting.md)

**The simulator demonstrates how some familiar laws can arise under explicit assumptions. It does not yet generate a common world that predicts the four data sets.** The field solver, quantum packet and gas each have their own state, equations, units and sources. The real-data script runs even if the simulator is absent. Its only local physics dependency is a separate stellar structure solver. The simulator has no independently calibrated prediction of an extra cost of sharing information.

## What survived

* The 3D periodic lattice solves a linear discrete Poisson equation with a point source and uniform compensating background. Local flux balance is a substantive assumption. In a smooth isotropic approximation a sphere encloses net source strength 1 − 4πr³/(3L³). Dividing by its area predicts **F ≈ 1/(4πr²) − r/(3L³)**. This explains why the field steepens near the box edge. The approximation ignores periodic images beyond the leading correction and cubic anisotropy.
* The ideal gas gives held-out R² = 0.99993 on four conditions with temperature defined from kinetic energy. The time-averaged change in floor minus ceiling force is 669.83, compared with 658.50 of imposed downward momentum per unit time. A useful approximate momentum balance. A downward kick is supplied by hand. Clipping positions at walls loses information, and the random collision partners in the wing test are sampled from the entire box. This particular code does not establish reversible local aerodynamics.
* The 1D transmission decreases from 0.198397 to 0.000062 over widths 2 to 8. Continuing the stipulated dispersion 1 − cos(k) to imaginary k gives κ = acosh(1 + V − E). The difference from the quadratic dispersion is real **within these two models**. Both simulations use finite grids. The comparison of energy swings varies duration and sampling interval along with timestep, so its 6.09 ratio cannot isolate a fundamental clock.
* Lean 4.16.0 compiled four related [proof files](https://github.com/jutaipal/self-abstracting-networks/tree/3cc2a306a9182c69523a5eb11efb5e6e822738cd/adversarial_self_abstractor/proofs) containing 46 theorem declarations across CompositionalPhysicsClosureTheory, LocalIdentityTransportGaugeTheory, HigherOrderScramblingEntropyTheory and SharedIdentityPhysicalCostTheory. [Printed axiom checks](gemini-lean.log) cover the authors' selected results. The dimension theorem intersects a stability definition requiring 1 ≤ D < 4 with a Weyl component formula giving D ≥ 3. Those physical conditions are inputs. The finite group identities are valid but the simulator must separately implement the corresponding transport.

## Force extrapolation

[Independent solver](force.py) · [Results](force.json). Same 197 development points with radii 2 to 6.5 and 374 outer points above 6.5 through 9.5. They share a deterministic grid solution and many share radii. This is a spatial extrapolation test. The analytic correction was checked after seeing the original failure.

| Predictor on the 24³ box | Outer R² |
| --- | ---: |
| Gemini's fitted graph including its smooth residual | −330.752 |
| Same displayed leading term alone, (2/23)/r² | −0.197 |
| Inverse square with least-squares amplitude | −0.170 |
| Log-linear power fit using radius alone | 0.916 |
| Continuum unit-source prediction with uniform background | 0.992 |

The graph receives both r and 1/r in [the original code](https://github.com/jutaipal/self-abstracting-networks/blob/1f673a13ef6d6578420648e3248ead5aff96f7f9/benchmarks/oblique_discovery/run_compositional_universe_sim.py#L128-L143). The residual makes extrapolation worse. The descriptive outer slope approaches −2.609, −2.066 and −2.011 on 24³, 48³ and 96³ boxes at the same radii. A local sink changes the 48³ slope to −5.220. With conservative but unequal link conductances the x and z gradient magnitudes at radius three differ by a factor of 2.14. The inverse-square approximation depends on geometry, isotropy and the form of the flux. The finite source value at one fixed spacing cannot establish physical regularization as spacing tends to zero.

## The wall and the phase

[Independent propagation](wave.py) · [All settings](wave.json). The original code multiplies one quadrant by −1 once, at time 4.75. Only 0.0103% of total probability is there. At the reported time 20 the group-velocity estimate puts the packet centre near x=30.3 and the screen at x=46. Only 1.16 × 10⁻⁸ of probability is on that screen for two slits without the pulse.

| Screen centre intensity with pulse divided by that without | Time 20 | Time 40 |
| --- | ---: | ---: |
| Two slits | 0.09669 | 1.00940 |
| Completely closed wall | 0.09377 | 1.00959 |
| No wall | 0.10235 | 1.00832 |

This rejects the interpretation of the reported ratio as evidence of two paths encircling a flux. A pulse can disturb a weak leading tail. It also fails to darken the centre when the main packet arrives.

**The closed wall is effectively transparent.** A full onsite step has phase VΔt = 6.25, almost 2π. The split propagator with height 25 at Δt = 0.25 is conjugate by a sign on wall sites to one with height −0.13274. Interior half-step signs cancel. The norm of the remaining difference after correcting the output sign equals the initial sign-change norm, 2.76 × 10⁻⁵. At time 20 the probability on x=26 through 45 behind a closed wall is 0.915851, 3.26 × 10⁻⁷, 3.23 × 10⁻⁷ and 4.31 × 10⁻⁷ at successively halved steps starting at 0.25. This is a timestep artifact if approximating a static barrier. If the discrete tick itself is fundamental, that particular tick simply does not implement the proposed obstruction.

A [positive control](controls.py) uses a four-site ring with a phase on a hopping link. At time π/2, opposite-site probability changes from 1 to less than 3 × 10⁻³² with π flux and returns to 1 at 2π. Moving the phase between links makes no appreciable difference. Cutting one bond removes the flux response. This is an example of the [Peierls construction](https://topocondmat.org/test/w2_majorana/Peierls.html). It tests a loop invariant absent from the one-time pulse.

Two further distinctions matter. Adding intensities from independent normalized one-slit evolutions would give total weight two. A bath model requires a joint normalized evolution and a partial trace. The reported third-order cancellation follows by squaring sums of three fixed amplitudes. Running all eight masks separately changes the Hamiltonian. At Δt = 0.0625 and time 40 the maximum absolute eight-mask contrast is 3.20% of peak three-slit intensity in the same linear model. Recombination cancels to numerical roundoff. Changing boundary conditions can do this within ordinary quantum theory, as discussed by [Magaña-Loaiza et al.](https://www.nature.com/articles/ncomms13987).

## Real data

[Replay](external.py) · [Scores](ladder.json) · [Independent labels and split audit](independence.json). The four sets of published scores reproduce at the reported precision. Some last digits of M3 cosmology parameters and errors vary, at most 0.0004. The same M number means a different model in each domain. The total BIC simply adds four independent scores, with 2, 8, 13 and 20 fitted parameters. From M2 to M3 the nuclear contribution improves by 6583.30 while the other three together worsen by 15.81. There is no test here of parameter sharing or a common microscopic law.

| Data | Reproduced comparison | Limitation |
| --- | --- | --- |
| Pantheon+SH0ES | 957 earlier and 516 later objects. RMS magnitude 0.1986 for matter only, 0.1451 for flat ΛCDM, 0.1451 with a mass–colour term and 0.1457 with extra dark-energy terms | The cosmological law is supplied. Diagonal errors omit survey covariance. Compare the [full analysis](https://doi.org/10.3847/1538-4357/ac8e04). |
| AME2020 | RMS 3.314, 2.729 and 1.683 MeV for M1–M3 | The model supplies shell closures and a 1 MeV discrepancy floor. All 747 test nuclei share an element with training, 650 have a training isotope one neutron away. |
| H I | M2 RMS 0.00416 cm⁻¹ for shells 11–25 | Shell and inclusion are derived from energy before splitting. NIST configuration labels independently reproduce all 90 assignments through n=25 and the filter excludes none of them. However all 13 shells from 13 through 25 contain only bracketed estimates. |
| Neutron stars | M1 has the lowest BIC, 4.79. M2 has almost identical χ² at a different squared sound speed, 0.55 versus 0.80 | Five summary constraints are reused for fitting and scoring. The grids differ between models. This is not a held-out precision determination. |

The [NIST catalogue](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?biblio=1&conf_out=1&j_out=1&level_out=1&spectrum=H+I&term_out=1) marks estimated and theory-derived levels. Excluding both classes leaves only shells 11 and 12 in the test. M3 now gives RMS 0.00121 versus 0.00410 for M2. This sensitivity check has too few independent shells to choose a model. The all-level M2 advantage survives independent shell assignment, but depends on which catalogue entries are counted.

## Would the proposed experiments distinguish the mechanisms?

The [controller counterexample](README.md) produces both interactions without a universal cost. A second problem affects the proposed test of gravity-mediated entanglement. Its phase 0.25115 radians and ideal concurrence 0.12524 reproduce. The code substitutes a positive margin proportional to visibility squared times concurrence. [An explicit two-qubit calculation](visibility.py) with independent local depolarization leaves exactly 0.85 single-particle visibility but a **separable** state. The smallest partial-transpose eigenvalue is +0.00850, versus −0.06262 before noise. See the [two-qubit separability criterion](https://arxiv.org/abs/quant-ph/9605038). This counterexample rules out a universal 3,054-shot guarantee or inferring classical gravity from a null at that visibility. It does not determine the noise in a real apparatus.

**Next discriminating test.** Fix a single local evolution, its units, symmetries and observation rule before seeing a second observable. Estimate one scale from dispersion, then predict the angular correction and tunnelling at new orientations, energies and widths without refitting. Compare with ordinary continuum dynamics, discretization errors and a model with independently fitted scales. A successful prediction in a simulation would establish consistency of the generated world. Physical evidence would require the same relation in independent measurements with instrument uncertainty bounded.
