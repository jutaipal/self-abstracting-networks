# Which measurements would expose a missing physical term?

1 January 2027 · `hasa-backward-forward` · [Research brief](Neutron_experiment_design.pdf) · [Sources and units](data/README.md) · [Plan](PLAN.md) · [Forecasts frozen before scoring](https://github.com/jutaipal/self-abstracting-networks/commit/337cd4c9a409a7f26b0d9680a7ce1b5ec051ee14) · [Lean results](Discrimination.lean)

**First check the relative calibration of neutrons prepared in levels 1 and 2.** A bias between them can imitate a new force. Conditional on that check, a six-transition design can distinguish ordinary gravitationally bound neutron states from six specified short-range perturbations. Existing measurements do not require any of these terms. This is quantum matter in a gravitational field. No test of gravitational quantisation follows.

[More observations from related studies](extension/README.md) test the source-mass phase offset at four withheld positions, examine the six neutron fits behind the 2023 mean and extend the clocks and white dwarf studies. The neutron calibration question remains open.

## What to measure

Measure individual resonance centres over one horizontal mirror. The following design uses six of the seven transition labels with tabulated frequencies in the earlier study. Frequency predictions use a reference acceleration of 9.804925 m/s². The last column gives approximate resonance locations for planning.

| Start | End | Reference frequency, Hz |
|---:|---:|---:|
| 1 | 3 | 462.922 |
| 1 | 4 | 647.097 |
| 1 | 6 | 972.340 |
| 2 | 4 | 392.564 |
| 2 | 5 | 560.924 |
| 2 | 7 | 865.816 |

* Interleave starts, repeat under monitored Ramsey phase and neutron velocity conditions, preserve counts and off-resonance bins. Independently calibrate frequency, phase, preparation and readout. A practical first test is a blinded injection of known offsets into the two preparation and analysis chains with a held-out calibration run. Such an injection alone cannot bound unknown atomic or neutron physics.
* Estimate each line separately before any shared acceleration fit. Retain the joint covariance and effects of changes to drive settings. A shared gravity fit could impose the very relationship one wants to test. A loop of exact level differences alone would also cancel a genuine potential shift. Here it is the **shape imposed by the Hamiltonian** that makes the test informative.
* A sufficient target is at most 8 mHz absolute error per good line and a bound of 2 mHz on the difference of the two starting-state offsets. The fitted common offset absorbs their midpoint, leaving 1 mHz per group. This gives 9 mHz total and allows one arbitrary bad reading. These are deterministic tolerances. A standard error of 9 mHz is insufficient as a certificate. Instrument feasibility and cost have not been demonstrated.
* Admit an extra term only if ordinary physics with the admitted nuisances fails, at least one alternative fits and a separately calibrated repeat predicts new data. Reject neither if both fit. Reject the menu if neither fits. Reserve 2→8 as a check and change phase and velocity conditions. A stable residual may also be an omitted apparatus effect.

## Hidden observations first

The analyst could see the literature. [Redaction](hide.py) retains settings, line assignments and reported uncertainties. [Design](design.py) sees no measured responses. We froze the rankings on GitHub before joining the key in [reveal.py](reveal.py). The earlier work already analysed some of the same data. This is retrospective reconstruction.

| Test at twice the quoted uncertainty | Chosen measurement | What remained compatible |
|---|---|---|
| Neutron spectrum, five Rabi readings | 1→3 (2012), 2→4 and 2→5 (2018) | Exact Airy and leading WKB. Equal spacing excluded. |
| Unknown neutron and acceleration scales | Turning height of level 2 | Only the standard scale among 0.5, 1 and 2 |
| Five clock comparisons | Tokyo Skytree | Only coefficient 1 among 0, 0.99, 1, 1.01, 2 |

**Neutron shape.** Seven triplets have distinct transitions. All seven made the same qualitative decision. The chosen nuisance-free statistic separates the Airy and semiclassical centres by 0.404 times its worst-case one-error-unit allowance. It separates equal spacing by 26.02 such units. The smallest summed error triplet gives 0.337 and 20.24 respectively. On the chosen triplet the exact prediction differs from the observation by 0.525 allowance units and WKB by 0.121. A forced nearest rule would pick WKB. Only the true assignment among [12 within-campaign permutations](out/permutations.json) retained Airy at twice the quoted errors. This small conditional check is not evidence for an advantage over the other triplets. The campaigns may have different offsets.

**Heights.** With D = ℏ/m, changing (D,g) to (k²D,kg) leaves every frequency unchanged and multiplies every turning height by k. This is a counterfactual with unknown scales. The selected height was 21.6 ± 2.31 µm, against 12.00, 23.99 and 47.98. Using its surviving scale predicts the other height at 13.72 µm against 12.2 ± 1.93. Both heights separately resolve this coarse choice at twice the quoted errors. At one error unit the chosen height rejects every option. A precise Ramsey repeat retains all three at two units. The three other later fitted frequencies reject all three together. None separates the three scales. These are correlated checks.

**Clocks.** At Skytree the prediction is 49337.076 and the observation 49337.8 in units of 10⁻¹⁸, a 0.16 combined-error discrepancy. The largest surveyed potential span chose the same experiment. Minimum absolute clock uncertainty chose JILA, which retained both 1% alternatives. Tokyo15 narrowly retained 1.01. A free factor converting the clock output to the predicted scale would absorb the redshift coefficient exactly. No claim about neutron forces follows from the clock result.

**Cross-campaign check.** Relative to local gravimetry the quoted 2021 neutron fit is high by 3.93 quoted errors, the later 1→6 mean by 0.87, and the later 1→7 with 2→9 joint fit is low by 2.07. These publication-level comparisons differ in precision, model, apparatus conditions and corrections. Do not pool them. We have no replicated common shift. [All hidden outcomes](out/recovery.json) and [historical fits](out/historical.json) are archived.

## Conditional search for an extra term

The quantum bouncer has an impenetrable mirror at zero and a potential mgz. Let z₀ = (D²/2g)^(1/3). We supplied the alternative

$$
\Delta V(z)=\beta m g z_0\exp(-z/\lambda),
\qquad \beta\in\{-0.01,0.01\},\quad \lambda\in\{3,10,30\}\;\mu\mathrm{m}.
$$

The amplitude is one percent of the characteristic gravitational **energy** at the mirror. These are deliberately chosen sensitivity tests, with no inference that such a force exists or is allowed by every other experiment. No continuous-range exclusion or mass-coupling interpretation. The [numerical calculation](propose.py) solves the perturbed eigenproblem at 4,096 and 8,192 cells with Richardson extrapolation. The largest shift change between the finer grid and extrapolation was 0.0032 mHz. The first-order wavefunction calculation differed from the finite shifts by at most 0.183 mHz. We used the finite shifts. Grid checks are empirical.

Across all five real Rabi measurements a simultaneous fit with common offset and reference-scale error needs 0.528 quoted-error units for Airy and 0.514–0.570 for the six perturbations, compared with 26.54 for equal spacing. All six perturbations and ordinary physics fit even without the two adjustments at twice the errors. This dataset lacks the resolving power for the proposed distinction.

### What the algorithms contributed

[Semantic Composer](../compose.py) binds gravity with quantum motion, field with clock and a gravity bouncer with an extra potential. The adapter checks the returned roles and supplies their meanings. The urHASA writer synthesises the two scales from dimensions. For three observed frequencies y with baseline f, the study also searches for a bilinear statistic fᵀMy invariant under adding any a + bf to y. Probing basis vectors and pair sums leaves one matrix direction. The urHASA writer synthesises its evaluation from terms fᵢ(yⱼ − yₖ), addition and subtraction in 481 attempted applications. The decoded [packet](out/writer.json) evaluates the contrast

$$
C=f_1(y_2-y_3)-f_2(y_1-y_3)+f_3(y_1-y_2).
$$

This cancels the two nuisance directions. Its absolute value divided by the sum of the absolute weights is the smallest maximum absolute error after adjusting the offset and scale on that triple. The historical calculation weights the denominator by the quoted errors. The physical hypotheses, nuisance family and numerical optimisation are supplied here. SC does not infer the interaction and the search is separate from the finite Boolean noisy-world planner on the urHASA branch. Direct linear algebra and independent minimax linear programming agree. The direct method is sufficient for this task.

### Why more channels help

For two fixed predictions each with an error interval on each reading, up to k bad readings per explanation are possible. They can produce the same transcript exactly when at most 2k channels have disjoint intervals. For families apply this to **every** pair of nuisance choices. At k = 1, delete any two indices. A contrast on the remaining readings must distinguish each alternative from the null. Two points can always be matched by a free affine adjustment at distinct reference frequencies. This makes five the minimum possible number, without promising that five are sensitive.

For each set of retained lines we take the strongest normalised triple and halve its separation. For a bound e both models have error allowance e, hence the factor of two. The minimum over deletions and alternatives gives a strict upper limit on admissible e. The triple formula is exact here. The minimax linear program has a dual contrast orthogonal to the constant and reference-frequency columns with L1 norm at most one. An extreme nonzero contrast needs at most three entries. The primal calculation independently checked every four-line subset. We assume equal measurement costs and equal absolute error caps. [All menus](out/menus.csv) use zero-based indices into [the numerical record](out/proposal.json).

| Individually resolved lines | Faults per model | Best bound using seven older labels, mHz | Best bound allowing nine labels, mHz |
|---|---:|---:|---:|
| 3 | 0 | 13.390 | 13.721 |
| 5 | 1 | 0.656 | 0.859 |
| 6 | 1 | 9.688 | 10.433 |
| 7 | 1 | 11.543 | 12.884 |

The nine-label six-line optimum uses 1→4, 1→6, 1→7, 2→5, 2→8 and 2→9. The two new lines have a **joint** published fit. That optimum requires separate estimates. We recommend the seven-label menu's six-line design for a first attempt. Its worst case comes from a 3 µm perturbation. The median six-line choice in that menu gives 6.447 mHz. Maximising the spread of unperturbed frequencies gives 0.473 mHz, and the largest raw signal criterion ties the winner under its tie-breaking convention. The six-line gain comes from retaining both starting levels even after two deletions. In the nine-label menu only balanced three-plus-three panels exceed 0.859 mHz.

## Failure under a second calibration offset

An [additional stress test](stress.py) allowed separate intercepts for each starting state. On the recommended six lines the tolerance falls to 0.103 mHz. The best six out of seven under that assumption replace 2→4 with 2→8 and reach only 0.185 mHz. Even optimising six out of nine gives only 0.342 mHz. Relative calibration matters more here than which six lines to include. A free multiplicative frequency change remains invisible to this diagnostic.

In [six-line simulations](out/six_simulation.csv), independent Gaussian errors of 3 mHz with a three-standard-deviation decision radius yielded zero false detections in 2,048 null draws. All 12,288 alternative draws excluded the null and retained some alternative, also with a random 1 Hz glitch on one line. A 40 mHz offset specific to start 2, *omitted from the fit*, induced false detections in 2,048/2,048 null draws. At 100 mHz noise, clean draws detected 0/12,288 alternatives. These are stress scenarios with reused noise across variants, not measured power. The [five-line simulation](out/simulation.csv) uses seed 20270106 and the six-line follow-up uses 20270107. Model 0 denotes the null and 1–6 follow the sign and range order in the proposal. The calibration stress export initially failed on mixed numeric and text keys. The approved correction standardised keys and the reruns include that test.

## Formal scope and replay

* [Discrimination.lean](Discrimination.lean) proves the count criterion constructively for integer readings and nuisance families. It also verifies cancellation of affine errors.
* [Panel.lean](Panel.lean) checks the 15 possible four-line subsets of the recommended six against six rounded perturbations. At 9,000 microhertz every subset has a witness for each perturbation. At 10,000 one alternative fails this test. The [generator](certificate.py) takes predictions rounded to microhertz from the numerical study.
* [Calibration.lean](Calibration.lean) proves the 8 + 1 mHz allocation and exhibits an ambiguous transcript at 355 microhertz with unrestricted offsets. This example is a counterexample to the guarantee, not the sharp limit. The numerical search finds a stricter limit. The Lean kernel checks arithmetic and logic, not physical inputs, eigenvalues, experimental feasibility or the whole Python optimiser.

Use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Lean 4.16.0 with project dependencies. Run from the repository root.

```sh
nohup bash benchmarks/urhasa/backward_forward/common_present/physics/design/replay.sh > /tmp/neutron-design.log 2>&1
```

The [replay](replay.sh) regenerates the hidden inputs, isolates the predictor, compares the choices before scoring and repeats all numerical outputs. The three Lean logs include no placeholders or Classical.choice. The urHASA, Semantic Composer and backward-forward suites passed 34 tests. No shared API changed. The [brief source](brief.py) uses ReportLab 4.4.10 and hashes the sorted JSON outputs in filename order.

* **Goal** — Expose a departure that ordinary quantum mechanics, the classical field and calibration cannot absorb.
* **Where I stopped** — The real data are fitted summaries. The best design assumes a common offset and controlled relative bias, with much tighter errors than these studies establish for a complete panel.
* **Clues toward a solution** — The strongest apparent signal can be a repeatable preparation bias. More precision under the wrong nuisance assumptions can make false discovery more reliable.
* **Likely unlock** — Raw individually fitted resonance scans, covariance, independent calibration and a held-out repeat under changed apparatus conditions. Replace equal costs with measured attainable line errors per unit time.
* **Smallest discriminating experiment** — Establish whether the two preparation chains can bound their relative bias first. If achievable, run the interleaved six lines. Otherwise use the two-offset analysis and report lack of resolution.

Jussi Taipale posed the question. OpenAI Codex (GPT-6) designed the study, wrote the adapters and proofs, and analysed the published estimates. No new physical interaction or tool advantage is claimed.
