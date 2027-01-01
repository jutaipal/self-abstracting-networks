# Compositional Theory of Everything

1 January 2027 · Research hypothesis · [Formal results and experiments](README.md) · [Predictive check](prediction/summary.json)

**Could the unity of physics lie in the rules for composing descriptions at different scales?** Different fields could use different primitives. The proposal earns predictive content when agreement across their overlap rules out a measurement that each field would allow on its own.

## Tests with published observations

[Testing transfer across source positions and observing programmes](physics/design/extension/README.md) found that adding a phase offset fitted at two positions nearly tripled prediction error at four others. Inverting the earlier stellar relation from Gaia observables also lost to simpler predictors on a separate observing programme.

[Read the four-page brief](physics/Compositional_Theory_of_Everything.pdf) or [inspect the measurements, predictions and ablations](physics/README.md). Combining the ingredients recovered standard neutron physics. Frequencies alone could not distinguish the two scales. Heights supplied the missing constraint. The composed clock prediction tied weak-field gravity, and a simple mass and temperature regression performed better on 16 held-out stellar radii. Direct algebra reproduced all three sets of forecasts.

[When composition predicts a missing observation](physics/loops/README.md) gives an exact criterion for differences of state values. A tree fits arbitrary readings. Closing a loop tests the rule. Neutral mercury selected reciprocal wavelength and 11 missing lines of ionised mercury had a mean absolute error of 0.0012 nm. The established Ritz combination principle and direct algebra gave the same forecasts. This is a reconstruction conditional on known line assignments.

[Can disagreement locate a missing distinction?](physics/loops/residuals/README.md) A coherent change to every transition involving one level disappears from every loop check. Merging distinct levels can create a measurable disagreement. On 70 deliberate mergers the nominal diagnostic made no calls. Relaxing the uncertainty assumption identified seven, six also found by the graph shortcut. Once the location was given, separations transferred between neighbouring measurements within a single experimental reference.

[Which gravity experiments would expose a missing term?](physics/design/README.md) The known measurements allow the standard spectrum and all six tested short-range perturbations. The proposed six-transition experiment first requires an independent check of the relative calibration of the two neutron starting states. A hidden calibration error can look like new physics even when the individual measurements are precise.

## What would count as a prediction?

Suppose the fine state evolves by $F$, the large-scale state by $G$, and $P$ tells an observer which large-scale state a fine state represents. An exact composition must satisfy

$$
P(F(x)) = G(P(x)).
$$

For a fixed observation map covering every large-scale state, the large-scale rule exists precisely when fine states that look alike still look alike after the update. If it exists, it is unique. This can depend on how often the observer samples the system. Swapping two bits while observing only the first gives no deterministic one-step prediction. After two steps the first bit must return to its initial value.

Semantic Composer proposed a nested structure from two supplied descriptions. A separate check tested agreement. Neither step establishes that nature uses two fundamental axiom systems. In the finite comparison, nested and joint codes tied after the nested code paid for the map. Both averaged 10.7393 bits per pair against 10 bits for the direct code.

## A measurement that can be ruled out

Consider five visits. Detector A reports one visit to each pair {0,4}, {1,5}, {2,6}, {3,7}, {8,9}. Withhold detector B, which counts visits to odd-numbered states. The first four pairs contribute exactly two odd states. **B must read 2 or 3.** A reading of 4 would contradict the joint model under exact calibration.

The 3,840 possible histories divide equally between the two allowed readings. Under the supplied extended graph, eight histories give 3 and two give 2. Counts become probabilities only with a specified distribution over histories. The graph is an assumption in this check.

If B then reads 3, all 1,920 histories allowed by the two detectors contain state 9. It can occupy any position. Reading 2 would instead select state 8. Neither reading distinguishes a history from its reverse. The resulting shared state is a candidate for a present, and the argument supplies no clock tying it to an observer's now.

## Masking one large-scale transition

For every four-state fine law, show the predictor just one entry of the two-state coarse law. Enumerate all six balanced maps and report every permitted value of the other entry. Commit to a prediction only when exactly one value survives. All answers are computed before loading the complete tables for scoring. The two masks of each table are dependent.

| Evaluation set | Masked cases | No consistent map | Both values possible | Correct / issued | Copy visible value on same cases |
|---|---:|---:|---:|---:|---:|
| All 1,024 pairs | 2,048 | 1,076 | 96 | 438 / 876 | 438 / 876 |
| 267 compatible pairs only | 534 | 0 | 96 | 438 / 438 | 304 / 438 |

The second row selects pairs using the full law, including the hidden answer. Perfect accuracy on issued predictions follows from that selection. The useful quantity within this class is how often the answer was forced, 438/534 or 82.0%. On unrestricted tables, predicting the missing bit succeeded exactly half the time. These are exhaustive synthetic checks. No independent physical observations have validated the hypothesis.

## What remains open

A compact rule can expand a state to $2^t$ bits from a replay message of $t+1$ bits plus a fixed decoder. This does not establish that physical entropy or shortest description length increases. Similarly, composing reversal-symmetric constraints can single out an event while preserving both directions of time.

The decisive physical test would fix a measurement map, sampling interval, model family and error tolerance on calibration data. Then withhold a distinct physical regime and compare the composed prediction against independently fitted laws and a single joint model, charging for interfaces, parameters and residuals. A discrepancy could also reflect hidden state, measurement error or a poor choice of scale.

## Reproduce

[Lean on scales](Scales.lean) · [Lean on histories](Present.lean) · [48 dependency checks](verification.txt) · [Masked predictions](prediction/predictions.tsv) · [Scoring code](prediction.py)

Run from this directory with Python 3.12. The masked check uses the standard library and the archived finite tables. No sampling or fitting is involved.

```sh
nohup bash -eu -c 'd=$(mktemp -d)
python prediction.py "$d"
diff -ru prediction "$d"' > /tmp/compositional-prediction.log 2>&1
```

The [original experiment](README.md#reproduction) has a separate replay command. The theory name was proposed by Jussi Taipale. OpenAI Codex (GPT-6) prepared this account and the finite checks.
