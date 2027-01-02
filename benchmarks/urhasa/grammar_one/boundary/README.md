# When the available experiments are insufficient

**The old measurements cannot detect these 144 changes if an apparently ordinary response persists.** A new simultaneous command resolves all 144 when its effects follow the ordinary composition rule. A physically different continuation that agrees on every old reading defeats every simultaneous command too. The difference between those cases cannot itself be inferred from the old readings.

[Research brief](output/pdf/When_experiments_are_insufficient.pdf) · [Protocol](PROTOCOL.md) · [Earlier intervention study](../intervene/README.md) · [Raw evidence](results/) · [Replay manifest](REPLAY.sha256)

2 January 2027 · Jussi Taipale and OpenAI Codex (GPT-6, reasoning setting unavailable). SAN urHASA-training-loop after e9dca14. Synthetic CPU study. No shared API or defaults changed. Protocol 8bd389b, old ambiguity and three-operation reader c970ff3, locked fixed panels d9157da, held-out panel scores af31ef1, one-pulse Red Plenty grid 6c8b37e, robustness and tests 14391092e41746aa58d4f07f23d007926e0e4c8a. The budget and robustness studies followed inspection of the earlier scores. They are descriptive follow-ups.

## Which conclusions are identifiable?

An ordinary history x gives four operations, each with one baseline permission and four responses to individual controls. Bit 5i is the baseline for operation i. Bit 5i+1+j is its permission when control j is on. From incomplete three-operation evidence the [earlier rule learner](../exceptions/README.md) predicted 94 ordinary histories. A full initial 20-reading observation y looks legal. This study considers either no change or exactly two altered readings. For each y, retain every possible x at distance zero or two. This defines the design problem before scoring any new arithmetic. No hidden partition, exception location or device identity is supplied.

For each possible history and admissible mechanism, form the entire available response vector. A requested verdict is identifiable exactly when it is constant on each class of identical vectors. If two histories disagree on the verdict and coincide on every query, even an adaptive test cannot distinguish them. Equal transcripts force the same distribution over the next query and the same answer to it. Conversely, a different vector supplies a separating measurement. With deterministic reset and a finite reachable set, measuring the full set suffices whenever all such pairs separate.

[identify.py](identify.py) reconstructs the shortest button programs using the urH-ASA writer and checks transition closure. The resulting 32 reachable settings and 20 sensors give 640 possibilities. Response functions were estimated previously on visibly inconsistent singles and intact cases. The target may follow any one of these empirical response laws, independently of the reference. The code carries alternatives with identical responses explicitly. It never discards one because a learned prior is small. [old.py](old.py) checks the predicted witnesses against every previous test ledger across four interface permutations and three arithmetic systems.

| Earlier response regime | Changed cases distinguishable from their clean counterpart |
|---|---:|
| Reducing participation suspends the change | 144 / 144 |
| An auxiliary switch suspends it | 144 / 144 |
| The change persists throughout | 0 / 144 |

There are 18 apparent codes with no alternative and 76 with one or more. In the worst case the new rule certifies the 18 clean cases and abstains on the remaining 220 histories, including all 144 changes. A matched reference can have exactly the same responses in the clean and altered worlds. Forced reference transfer previously missed 144/144 under selective persistence. Evidence of insufficiency does not show that a particular target really changed.

## What the learner can design

We supplied one additional hardware capability, overlapping existing controls before reading the existing arithmetic sensors. No pulse subset, sensor set or composition rule was supplied to the search. This is a candidate extension to the old simulator. Its behavior on concealed changes requires an assumption or independent evidence.

[calibrate.py](calibrate.py) uses the existing SC and urH-ASA pipeline on seed 88101. For each of 22 ordinary three-operation states and three receivers, observe baseline, each of the other two controls, then both together. This uses 264 numerical readings and is distinct from the 20 readings on a new target. The contrast against baseline was supplied. The four combinations 00, 01, 10 and 11 occurred 36, 12, 12 and 6 times. The finite writer found the joint effect from AND, OR and NOT in 165 candidate applications. The [encoded program](results/composition.json) computes (u OR v) AND NOT (u AND v). It checked commutativity, associativity and identity before extrapolation. Inferring a universal hardware law from those checks would be unjustified.

Four held-out quartet systems (88102–88105) each fitted their own arithmetic reader. Their normalized coefficients are disjoint from one another, calibration and the preceding three banks of experiments. In each, SC fits 1,536 examples per operation. The writer parses 80 computations on 64 inputs each. The training system uses 60 computations. All 6,016 ordinary pulse readings per test bank agreed with the learned program using a separately implemented register simulation. [Integer observations](results/integers.npz) preserve these values, fallback choices, origin pairs and stress pairs. These are numerical replications of the same structural cases. They do not multiply the number of independent hidden changes.

## Minimum fixed intervention

Activate A, B and C at once. Read A, B and D. Compare the number of positive responses with the prediction from the apparent ordinary table. The 3 controls and 3 readings describe one setting. The sum uses all three sensor outputs. It is not one free scalar reading. [design.py](design.py) exhausts all 11 subsets of at least two simultaneously active controls and 15 nonempty receiver sets. Twelve minimum 3-by-3 designs work.

| Maximum active controls | Maximum readouts | Best fixed panel | Best chosen after observing y |
|---:|---:|---:|---:|
| 2 | 1 | 48 / 144 | 86 / 144 |
| 2 | 2 | 96 / 144 | 140 / 144 |
| 2 | 3 | 120 / 144 | 142 / 144 |
| 3 | 1 | 72 / 144 | 88 / 144 |
| 3 | 2 | 120 / 144 | 142 / 144 |
| 3 | 3 | 144 / 144 | 144 / 144 |

These counts assume that simultaneous pulses follow the ordinary wiring. There were zero mismatches on 94 clean cases. They measure positive detection. A lack of mismatch need not exclude every alternative on a smaller panel.

**Lower bound.** Comparing the ordinary catalogue finds six mutually disjoint pairs of changed cells, one for each unordered link. Two apparent observations each allow all six alternatives. A pulse tests link ij when i is observed and j is stimulated, or conversely. If two controls are omitted their mutual link escapes. The same holds for two omitted receivers. Thus even a panel chosen after seeing y needs at least three controls and three readouts in the worst case. With three of each the omitted indices must be different. The sum is sufficient because a change that affects two observed endpoints moves both in the same direction. Direct integer replay checks every panel. If only pairs can be stimulated, two distinct settings suffice with all receiver outputs available, conditional on pair pulses being reliable. One cannot suffice.

**What information is actually transmitted?** Coloring the graph of pairs of measured outputs by opposite bits tests if a fixed binary compression exists. With three controls and three readouts the count distinguishes each alternative from its own prediction. It cannot in general be reduced to a fixed bit before comparison with that prediction. With all four controls and all four readouts one fixed bit of the count suffices. It is one exactly when the count is two or three. This also requires the underlying sensor measurements.

## Which extension is safe to rely on?

For commands through width h the hidden case responds like apparent table y. Above width h the intervention reaches the original mechanism x. At h = 4 all commands are compatible with the apparent state. Old pulse observations and intact calibration are identical for all h. [live.py](live.py) tests frozen panels. [robust.py](robust.py) chooses with a specified upper bound on h. It credits a guaranteed detection only when every allowed continuation distinguishes the pair.

| Maximum width still affected | Smallest universal single setting | Guaranteed hidden detections | False alarms |
|---|---|---:|---:|
| 1 or 2 | 3 controls, 3 receivers | 144 / 144 | 0 / 94 |
| 3 | 4 controls, 3 receivers | 144 / 144 | 0 / 94 |
| 4 | None | 0 / 144 | 0 / 94 |

Under the full union, a mismatch is still evidence of change. If all new commands can inherit the anomaly, a matching reading cannot rule out an indistinguishable origin. The rule abstains on 76 ambiguous clean cases when all hidden changes reveal themselves and on 220 cases when none does. Reassigning complete original response panels within baseline strata (seed 88181) gave 99.41 hits and 63.99 false alarms on average. None of 999 matched permutations equalled the perfect triple-pulse result. The corrected descriptive tail fraction is 0.001.

## Red Plenty and a negative transfer result

[budget.py](budget.py) re-estimates the previous Red Plenty weights on the 22 historical schedules, excluding each whole schedule when predicting it. It reproduces the saved prior. The continuous mixer assigns weight 0.575 to the conditional estimate of an effect given baseline agreement. Its grouped objective goes from 0.25 to 0.228638. Off maximizes the number of alternatives separated. On maximizes their weight using the same interventions and sensors. Ties prefer fewer readouts and then fewer controls. Both arms use a single simultaneous setting per target.

Uniform test totals agree throughout the budget grid. With two controls and one receiver, each caught 86 cases. Reweighting by the fitted prior itself gave off/on coverage 62.31% / 67.59%. Reversing that weighting gave 48.91% / 41.49%. Those are sensitivity calculations. There is no evidence that the actual incidence of changes follows either weighting. Under either policy, allowing three controls and three receivers gave 144 hits with 406 sensor readings across the 238 cases versus 714 for a panel applied unchanged to all. These are additional readings after the initial observations.

The cheaper policy tuned for h = 1 detected only 12/144 when h = 2. Optimizing against both possibilities restored 144/144 at the same sensor cost by using wider pulses. Neither weighting solves full persistence. [Complete budget grid](results/budget_check.json) · [Worst-case grid and permutation ledger](results/robust_check.json)

## A prospective alternative if the old state is gone

For this zero-or-two-change family, record one direction of each of the six links while the system is intact. Store whether the sum of their six permission bits is odd. Each admissible change flips exactly one of these selected bits. Comparing that bit with the current parity detects every such change even when the current system has permanently adopted the new grouping. No record made exclusively from the current state can recover the missing bit.

The six sets of differing coordinates are disjoint. Every fixed recorder using these individual cells must touch all six, and one direction of each gives 64 minimum supports. At least two distinguishable messages are necessary, so one stored bit is optimal. [The design search](results/history.json) recovered both possible binary parity folds and their supports. The combinatorial result is independent of the pending numerical recorder test. It requires matched provenance and an actual earlier measurement, and does not cover arbitrary multiple faults.

## Verification status and open limits

- **Verified** — The fixed simultaneous experiments, old transcript certificates, exhaustive panel grid, prior ablation and robustness analysis. The 13 files in REPLAY.sha256 reproduced byte for byte in 12.44 s with 121,364 KiB peak child RSS. Eight new tests, 60 preceding benchmark tests and 44 library tests passed. An external AnyIO pytest plugin issued a deprecation warning.
- **Pending correction approval** — [The separate sequential audit](CHECKPOINT.md) reaches 22 scalar partitions on two cases. Its caller stopped before invoking the 20-column C++ verifier. The numerical historical recorder comparison in [record.py](record.py) stopped on a Python tuple versus a JSON list. The wire code and normalized representations match. Both drafts are retained unmodified for diagnosis. Neither draft is invoked by the fixed-panel replay. No claim of a completed arbitrary sequential optimum or of a numerical recorder stress test is made.
- **Disproven** — Any successful experiment on intact controls also reveals a hidden change. A cheap priority order always transfers to wider faults.
- **Goal** — Detect an arbitrary historical change without assuming that a selected command restores the old response.
- **Where I stopped** — A permanently altered apparatus can have the same output as a clean one on every allowed command.
- **Clues toward a solution** — One independently acquired historical bit closes the gap on this family. More simultaneous controls alone cannot close it in every extension.
- **Likely unlock** — Use an independently timed sensor, an authenticated earlier record or a calibrated physical perturbation reaching the original mechanism. Test on new mechanism families before generalizing. These results do not establish analogous behavior in a brain or a trained network.

## Reproduce the completed experiments

From a disposable checkout at the repository root with the SAN dependencies, Python 3.12.16 and NumPy 2.3.5. The brief also uses ReportLab and Liberation Sans.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd benchmarks/urhasa/grammar_one
nohup bash -eo pipefail -c '
bash boundary/replay.sh
python -m unittest -q verify_grammar branch.tests sharing.tests sharing.test_sampler incomplete.audit incomplete.test_implications incomplete.test_witness exceptions.tests paired.tests intervene.tests
(cd boundary && python brief.py)
cd ../../..
python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_urhasa_noisy.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py
' > /tmp/san-boundary.log 2>&1
```
