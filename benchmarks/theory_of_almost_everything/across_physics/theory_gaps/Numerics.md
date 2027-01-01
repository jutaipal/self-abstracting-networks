# Earlier checks and simulation controls

These exploratory calculations preceded the request to take a physics-free approach. They are archived separately from the [first-principles proofs](README.md). No model forecast below enters the Lean data check.

## Two sequences can fit one distribution

[Protocol](PLAN.md) · [Program](projection.py) · [Counts and probability tables](controls.json)

A digit below five ends the current lifetime. After an event the next tick starts another lifetime. We provided the tick length and threshold, so matching the survival curve would say nothing about how a physical rate originates. For each horizon count only starts with enough remaining ticks. The first 100,000 decimal places were computed twice at different precisions. Shuffles preserve the digit counts. A periodic control cycles through 0 to 9.

| Simulated input | Survives one tick | Three | Six |
|---|---:|---:|---:|
| Ideal fair independent decisions | 0.50000 | 0.12500 | 0.01563 |
| π | 0.50113 | 0.12450 | 0.01537 |
| √2 | 0.49865 | 0.12418 | 0.01517 |
| Shuffled π | 0.49736 | 0.12456 | 0.01519 |
| Shuffled √2 | 0.49662 | 0.12561 | 0.01515 |
| Periodic | 0.20000 | 0.20000 | 0 |

The two unshuffled rules give identical answers on **24,948 of the final 50,000 ticks**. A one-digit lag matches 24,975 for π and 25,041 for √2. Self-replay matches every tick by construction. No real event records were predicted. No normality conclusion follows. A physical hypothesis needs to fix a clock, assignment of events to digits, starting location, missing-event handling and any calibration before collecting a new ordered sequence. Charge for all of them.

A separate two-setting algebra check enumerates 16 local deterministic assignments. All have score ±2. A supplied two-component amplitude model gives 2.828427, deletion of its off-diagonal entries gives 1.414214 with the same settings, and a joint parity rule gives 4. Each one-site distribution is uniform in all three tables. These are constructed examples. Only the local bound and the joint counterexample are formalized in Lean.

## Complexity gaps on a previous seven-model menu

[Source experiment](https://github.com/jutaipal/self-abstracting-networks/tree/0d08b2abd3ebd61ae2061eef9ab7ee32b2767a3f/benchmarks/urhasa/backward_forward/common_present/physics/design) · [Numerical input](https://github.com/jutaipal/self-abstracting-networks/tree/0d08b2abd3ebd61ae2061eef9ab7ee32b2767a3f/benchmarks/urhasa/backward_forward/common_present/physics/design/out/proposal.json) · [Measurement ledger](https://github.com/jutaipal/self-abstracting-networks/tree/0d08b2abd3ebd61ae2061eef9ab7ee32b2767a3f/benchmarks/urhasa/backward_forward/common_present/physics/data/README.md) · [Later estimates](https://github.com/jutaipal/self-abstracting-networks/tree/0d08b2abd3ebd61ae2061eef9ab7ee32b2767a3f/benchmarks/urhasa/backward_forward/common_present/physics/out/errors.csv) · [Reanalysis](gaps.py) · [Raw scores](scores.json)

The fixed decoder is given the previous baseline (ID 0) and six exponential perturbations (IDs 1 through 6 in the order in predictions.json, range in micrometres followed by signed amplitude). We kept the seven lines common to the published panel search. The five earlier observations are in rabi.csv. The three later rows in later.csv are one correlated, model-dependent consistency check. The remaining repeat enters the nine-reading Lean exercise only. This is retrospective. These menu entries are comparisons within the supplied model family. They do not test a theory of composition against all other explanations.

| ID | Range and sign | Worst early error in quoted units | After affine calibration | Early residual bits | Worst later fixed error |
|---:|---|---:|---:|---:|---:|
| 0 | Baseline | 1.064 | 0.528 | 1.708 | 10.920 |
| 1 | 3 − | 1.008 | 0.517 | 1.559 | 8.694 |
| 2 | 3 + | 1.121 | 0.538 | 1.869 | 13.143 |
| 3 | 10 − | 0.807 | 0.514 | 1.153 | 5.298 |
| 4 | 10 + | 1.321 | 0.570 | 2.525 | 21.202 |
| 5 | 30 − | 0.796 | 0.514 | 1.184 | 2.582 |
| 6 | 30 + | 1.333 | 0.547 | 2.504 | 23.118 |

At twice the quoted errors all seven fit the early data. Only the true label allocation among twelve within-campaign permutations allows a fit at that threshold. This small diagnostic checks gross dependence on labels. At one quoted error only IDs 3 and 5 fit. Allowing a common offset and a slope against reference frequency restores all seven. At twice the quoted errors **none** fits all three later estimates at fixed calibration. Pooling these as independent replicates would exaggerate the evidence.

For illustration use sum of squared standardized errors divided by 2 ln 2. This is relative Gaussian log loss in bits assuming independent errors, up to common constants. It is separate from the hard fit test. Under three-bit IDs, 3 beats 5 by 0.03088 bit. At the wider cutoff give the baseline code 0 and extensions a leading 1, a sign bit and two range bits. Now 0 beats 3 by 2.44493 bits. The best extension buys just 0.55507 bit of fit. The model identifiers condition on a shared decoder and menu. These scores are not universal program lengths.

## How precise must a discriminating experiment be?

Use the six settings already chosen on the other branch. Allow an arbitrary affine calibration against reference frequency f and one arbitrary bad line per explanation. Two transcripts can coincide at good-line error radius r exactly when some four settings admit an affine fit to their prediction difference with maximum residual at most 2r. Necessity follows by intersection. For sufficiency take the midpoint on those four and assign one of the two remaining settings to each explanation.

For each subset eliminate the intercept. Each pair of different frequencies gives a slope interval with center equal to the pairwise slope and half-width t times the sum of the error weights divided by the frequency difference in absolute value. At common tolerance t all intervals must intersect. The minimum t is the largest center separation divided by the sum of the two width coefficients, also checking equal-frequency pairs separately. Rational arithmetic is exact for the archived decimal inputs. It gives no guarantee on the underlying numerical eigensolver.

The early near pair 3 and 5 separates for radii strictly below 18.985 mHz (rounded). At 9 mHz the baseline separates from every extension. Pairs 1 and 5, and 2 and 6, can still coincide. At most five of seven are jointly pairwise separable. At 7 mHz all seven separate under these assumptions. These are conditional deterministic bounds. No apparatus feasibility or control of extra calibration errors follows.

## Replay

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0. Seed 20270101 for the shuffles. [Independent check](check.py) compares 7 calibration fits and 315 subset fits to linear programming and tests ties and empty sets. Replays of both numerical outputs matched byte for byte.

```sh
nohup python gaps.py > gaps-replay.json
nohup python projection.py > projection-replay.json
nohup python check.py
cmp gaps-replay.json scores.json
cmp projection-replay.json controls.json
```
