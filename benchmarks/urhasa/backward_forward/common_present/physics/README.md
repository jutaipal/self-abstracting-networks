# Compositional Theory of Everything · measurements and attribution

1 January 2027 · [Research brief](Compositional_Theory_of_Everything.pdf) · [Question and theory](../Compositional_Theory_of_Everything.md) · [Plan](PLAN.md) · [Sources and units](data/README.md) · [Scores](out/summary.json) · [Individual errors](out/errors.csv) · [Four matched runs](out/ablations.json)

**Result.** Quantum mechanics in a classical gravitational field explains bound neutron transitions which neither isolated ingredient specifies. The search recovered familiar physics. It produced no advantage over a human-specified joint law on neutron frequencies, over weak-field general relativity on clock gradients, or over an empirical mass and temperature regression on stellar radii. This study neither quantises gravity nor establishes a new fundamental law.

## Where the pieces come from

At a particular resolution a piece is a rule with inputs and measurable consequences. It can be another composition at a finer resolution. The neutron example uses a kinetic operator, a reflecting boundary and a candidate confining field. A white dwarf model substitutes an effective pressure law for the motion of many electrons. These choices reflect earlier science. The observations select among a limited set of ways of combining them. They do not tell us that the universe has a unique assembly history.

There is a concrete ambiguity even within the standard neutron model. Let $D=\hbar/m$, $\ell=(D^2/g)^{1/3}$ and $\omega=(g^2/D)^{1/3}$. All the transition frequencies depend on $\omega$ alone once the dimensionless spectrum is fixed. For any positive $k$, changing $D$ to $k^2D$ and $g$ to $kg$ preserves every frequency while multiplying every turning height by $k$. This is a parameter-identifiability statement when those constants are unknown. It does not propose varying the measured constants of nature.

* [Three counterfactuals](out/alternatives.json) have identical frequency ratios to floating-point accuracy. Their mean absolute errors on two independently sourced neutron heights were 7.47, 1.96 and 20.81 µm for k = 0.5, 1 and 2.
* After scoring, [inverse.py](inverse.py) used the two heights as extra inputs. UrHASA.fit recovered both translations in the algebra of dimensions, including $g=\ell\omega^2$ and $D=\ell^2\omega$. The angular frequency scale comes from an unweighted least-squares fit to five early lines, the length scale from a weighted fit to the first two heights using the quoted errors in quadrature. Airy roots and the mirror boundary condition fix the dimensionless factors. We obtained [g = 8.799 m/s² and D = 5.065 × 10⁻⁸ m²/s](out/inverse.json), about 10.3% and 19.6% below their references. Shared systematics and two imprecise heights limit interpretation. These are input-based reconstructions, separate from forecasting.
* A second observable helps when it varies along a direction the first observable cannot see. Repeating the same kind of observation at higher precision cannot remove this exact ambiguity.

## What the programs did

No shared API changed. [compose.py](compose.py) calls the branch's SemanticComposer.compose in automatic mode with a supplied base and injection. SC constructs a structural nesting plan. The adapter reads the roles, supplies their physical dimensions and demands one common length. The five and ten training rows fall below the 40-row minimum for the separate numerical residual stabiliser. The experiment uses the structural composer. We did not replicate rows to make a numerical gate run.

The existing urHASA writer searches exact rational dimension vectors with product, quotient, square, cube, square root, cube root, fifth power and fourth root. Primitive inputs are D and g, K/G and M, or c and g. It synthesizes a length, serialises the result, decodes and checks the packet, then evaluates it numerically. [Search paths and packets](out/translation.json) include each attempted count. The first uncontracted stellar search exhausted 120,000 applications at exponent 8/5. The final adapter cancels the common time dimension of K and G first and makes fifth powers and fourth roots available. This human intervention matters. The monoterm scales have no ambiguity from dimensionless input products because the remaining unit vectors are linearly independent. Units alone never fix dimensionless coefficients or select the correct governing equation. All scale writers stopped at a single stage. There is no evidence here for a gain from recursive vocabulary learning.

The numerical operators, boundary conditions, candidates, priors, estimators and comparisons were written for this study. SC and urHASA were not trained from raw experimental traces. [fit.py](fit.py) performs the model selection. Results are retrospective, with public literature accessible before analysis. Training and scoring run in separate processes. The fit directory contains only training responses and test covariates. The graph of a calculation and its algebraic expression can represent the same mapping.

## Tests on published estimates

### Neutrons

A half-line Schrödinger operator has dimensionless kinetic term $-\tfrac12 d^2/dx^2$ and potential $x^p$ with $x=z/\ell$. The kinetic term, dimensional scaling and Dirichlet boundary are supplied. Only p is selected. We use local gravity from a separate stationary instrument. The alternative powers have the same reference normalisation at x = 1. The three-point finite-difference tridiagonal eigensolver uses 4096 and 8192 cells with Richardson extrapolation. The distant boundary is at 30 units, or 80 for the shallowest potential. The selected spectrum agrees with the analytic Airy solution to within 0.000001 Hz.

[Five Rabi measurements](data/neutrons_train.csv) select p = 1 from 0.5, 1, 1.5, 2 and 3 by Hz MAE. Each leave-one-out fit also selects 1. Giving each candidate a separately fitted amplitude still selects 1. **All 12 within-campaign reassignments select 1.** The true pairing has the smallest MAE, 1.038 Hz versus at least 39.87 for the other assignments. The winning label is therefore a poor discovery test. The exact ranking is 1/12 under this limited control.

| Forecaster | MAE on three later lines (Hz) |
|---|---:|
| Selected power and independently supplied g | 0.5124 |
| Conventional Airy solution, same inputs | 0.5124 |
| Airy solution, scale fitted on training data | 0.1280 |
| Semiclassical shifted power, fitted scale | 1.7020 |
| Empirical power, fitted scale and exponent | 5.7897 |
| Equal spacing, fitted scale | 164.5980 |
| Additional hard wall, free quantum box, fitted scale | 723.1118 |

The 2018 repeat of 2 to 4 is separate (absolute error 0.094 Hz). The later estimates for 2 to 7, 1 to 6 and 2 to 8 are all higher than the fixed-scale prediction by 0.414, 0.502 and 0.621 Hz. These discrepancies exceed the quoted errors. Some reported frequencies are calculated from a common fitted gravitational acceleration using this very spectrum. Treat the trio as **one model-dependent consistency check**. No combined significance is justified. The separate height check was added after identifying this dependence. It uses a different, earlier observable with its own model-dependent extraction. Predicted heights 13.72 and 23.99 µm compare with measured 12.2 and 21.6 µm.

Classical gravity by itself has no discrete quantum line index. Removing gravity from the one-mirror quantum problem removes the bound ladder. The fitted box has an extra boundary. It is a surrogate. We assign no artificial error to a theory that supplies no prediction.

### White dwarfs

Predict R from measured M in solar units and optionally effective temperature T. Balance a polytropic pressure $K\rho^\gamma$ against gravity. The scale is proportional to $(K/G)^{1/(3\gamma-4)} M^{(\gamma-2)/(3\gamma-4)}$. The intercept absorbs K/G and structure constants. Each of four exponents can include a fixed factor $\sqrt{1-(M/1.44)^{4/3}}$ and a fitted temperature power. Extending the cutoff to other exponents is phenomenological. Fit by unweighted log least squares, selecting the lowest pooled out-of-reference MAPE across ten historical measurements from eight references. CSS41177 is never split between folds.

[Candidate 7 of 0–15](out/dwarfs.json) gives $R=\exp(-4.38273)M^{-1/2}\sqrt{1-(M/1.44)^{4/3}}(T/10000)^{0.17422}$. Every single-reference deletion chose the same model, but the resulting test error ranged from 3.67% to 6.90%. The effective exponent 8/5 should not be interpreted as a discovered equation of state.

| Model | Mean absolute percentage error on 16 new stars |
|---|---:|
| Mass and temperature log regression | 3.97% |
| Search without cutoff | 4.64% |
| Selected composition | 5.03% |
| Fixed 5/3 exponent with optional corrections | 5.56% |
| Mass log regression | 11.46% |
| Nonrelativistic degeneracy with fitted normalisation | 11.94% |
| Search without temperature | 12.48% |
| Cold Nauenberg | 12.80% |
| Temperature only | 13.48% |
| Constant | 15.36% |
| Fixed density scaling | 19.13% |

The composition won on 5/16 systems against empirical mass plus temperature. Its paired error difference was +1.06 percentage points (95% within-paper bootstrap interval −0.05 to +2.18). The same table's rounded literature ratios imply about 1.83% for helium cores below 0.50 solar masses and carbon–oxygen elsewhere. These ratios use the observed radii, so they provide context only. We did not use them in fitting. The mass-only and fixed-density controls are surrogates. Without an equation of state, gravity does not fix a radius. The quantum pressure law on its own supplies no gravitational confinement.

[Controls](out/controls.tsv) use seed 20270101 and 9,999 draws. Each 16-digit hexadecimal string indexes the test rows in file order from 0 through f. No radius permutation gave a lower or equal error, either across the full sample or within two mass bins split at 0.50. These are conditional diagnostics for association under label exchangeability. They cannot establish superiority over the regression. The bootstrap treats binaries as distinct and misses shared calibration, fitting uncertainty and publication effects. Only one paper is held out. Radius, temperature and mass estimates may have correlated errors.

### Clocks and general relativity

[Supplementary test](checks.py), added after the main analysis. With g and c the writer returns the length $c^2/g$. Choose a coefficient among 0, ±0.5, ±1 and ±2 for fractional clock shift per height, using one 33 cm aluminium-clock experiment. Its choice is +1. The fractional shift cancels the atomic carrier. The composed rule equals the usual weak-field gravity prediction. It has no quantum advantage. The two strontium results in [extra scores](out/extra_scores.json) are 0.48 and −0.57 quoted uncertainty units from the predicted gradients, versus −4.26 and −4.77 for no field. This tests clock rates, not gravitational quantisation.

## Attribution and the remaining question

[ablate.py](ablate.py) crosses SC versus direct component wiring with urHASA versus linear algebra solving the same units. The four calculations selected the same models and differed by at most 7.8 × 10⁻¹⁵ in relative forecast. Clock data are supplementary. No predictive advantage from these two tools was measurable conditional on the allowed family. The experiment does not measure human or AI discovery speed, creativity or the historical attribution of the original idea.

- **Goal** — Test whether access to SC and urHASA improves the discovery of good hypotheses.
- **Where I stopped** — One scientist–AI conversation, known model families, and retrospective measurements cannot estimate that counterfactual.
- **Clues toward a solution** — The two ways of calculating the same formulas agree. More than one experiment can distinguish decompositions invisible to frequency measurements.
- **Likely unlock** — Randomise tools before anyone proposes primitives. Preserve all proposals, including failures, budgets and timestamps.
- **Smallest discriminating experiment** — Use unfamiliar tasks split by generating family, four tool conditions and identical scientist and model availability. Have an independent evaluator conceal data. Score held-out error, calibration, total description length, abstention and time to a valid solution. For the physics question, predict raw resonance scans including off-resonance bins under frozen instrument calibration.

## Reproduction and provenance

From the repository root with the branch dependencies, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, use

```sh
nohup bash benchmarks/urhasa/backward_forward/common_present/physics/replay.sh > /tmp/cte-replay.log 2>&1
nohup python -m pytest -q tests/test_urhasa.py tests/test_semantic_composer.py tests/test_backward_forward.py > /tmp/cte-tests.log 2>&1
```

The [replay](replay.sh) runs twice, compares the forecasts before reading targets and compares all results byte for byte. Both runs matched and all 34 targeted tests passed. Different BLAS, SciPy or platform builds may change final digits. [brief.py](brief.py) renders the PDF with ReportLab from the numerical record at `75c0efc0`. The digest concatenates the bytes of all JSON files under out in filename order. See [plan](PLAN.md), [data sources](data/README.md), [predictions frozen before scoring](https://github.com/jutaipal/self-abstracting-networks/commit/1c8f8f7ff676c91560846d9e404c97aa857c3721) and [test scores](https://github.com/jutaipal/self-abstracting-networks/commit/475f454fdf7636364b65a5a74daa3215adb147ce).

Jussi Taipale posed the questions and requested the comparison. OpenAI Codex (GPT-6) selected these datasets, designed and executed the checks and wrote the report. The physical laws and measurements come from the cited work. No claim of novelty or physical unification is made.

[When composition predicts missing observations](loops/README.md) separates what the neutron graph fixes from what comes from the supplied law and tests a learned relation on measured mercury lines.

[Experiment design with hidden neutron and clock observations](design/README.md) follows up the scale ambiguity and derives a calibrated six-line test for six specified perturbations. The catalogue alone does not require an additional force.
