# Detecting a change that looks like an ordinary sharing rule

1 January 2027 · Jussi Taipale and OpenAI Codex (GPT-6, reasoning setting unavailable) · SAN urHASA-training-loop after 6a17972 · synthetic CPU pilot. No shared API, simulator or scorer changes.

[Research brief](output/pdf/Seeing_a_hidden_change.pdf) · [Previous study](../exceptions/README.md) · [Numerical evidence](results/) · [Replay checksums](REPLAY.sha256)

The original 20 measurements could conceal 144 two-response changes. A second observation with one uninvolved operation removed resolved all 144, **conditional on the exception disappearing**. Even a different baseline was manageable if it stayed fixed through the second round. Separately, measuring a familiar pair in a new context recovered all 64 missing predictions. Being able to change context while preserving the right relationship was essential to both results.

## What was known when

The user asked “OK, go on”. We followed the two losses identified in 6a17972. The [protocol](PROTOCOL.md) was committed at ffc1be8, the fitted readers, first plans and [acquisition options](ACQUISITION.md) at 6d97359. Paired scores and unscored acquisition choices followed at 4805448. The acquisition scores and [expanded question](FOLLOWUP.md) are at 87b75ba. The expanded results and [mismatch test plan](GUARD.md) are at 5a1c41c. Final controls, traces and checksums are at 3160867f55a0d32aeb3d4b79cccb723af5ce83bd. The later stopping and consistency tests are exploratory. No policy was selected on independent real data.

## 1. A second measurement channel

Each row i of a four-operation table holds a baseline bit and four permissions under transient controls j. A bit indicates whether a nested calculation is permitted. Bit 5i is the baseline, bit 5i+1+j is the controlled response. The [learned catalogue](../exceptions/results/model.json) defines 94 ordinary tables. The observed quartet y is known in full. No original table, suspect location or hidden grouping is passed to the planner.

For the two-change test, possible origins x are y itself and each legal table differing from y in two positions. Each extra reading chooses a receiver and optional control, removes the first site used by neither and runs the corresponding three-site calculation. In the stable experiment it returns the restriction of x. In the reset experiment the new table t can be any legal table with the same vector of controlled XOR baseline responses as x. This permits one simultaneous reassignment of permission bits across groups, shared by all subsequent readings. A fresh exception on the triple falls outside this model.

The arithmetic coefficients were drawn with seed 86800, excluding all normalized pairs in the preceding test banks. For each seed 86801–86804, [freeze.py](freeze.py) fitted urH-ASA and Semantic Composer readers for a quartet and separately for each of its four triples. [check.py](check.py) compared scalar integer evaluations to direct arithmetic and decoded permissions for all 94 settings, including the blocked responses. The actual policy reads the cached integers one at a time. [fits.json](results/fits.json) and [integers.npz](results/integers.npz) preserve the fits and sensor records. The four arithmetic systems repeat the same structural test. We count each structural case once. The costs below **exclude calibration and the 20 initial readings**.

### Minimum worst-case cost

For live worlds S, stop at zero if their labels agree. Otherwise use one plus the minimum, over splitting queries, of the larger remaining child depth. The [C++ search](../sharing/exhaustive.cpp) and a depth-constrained expected-cost search use the same menu. The fixed design must intersect each difference set between opposite labels. [Tests](tests.py) independently check two-change fixed subset counts and proposed paths. In the stable case all candidate differences for a given y are disjoint reciprocal links. On a clean path one direction of every candidate link is necessary and sufficient.

| Follow-up | Minimum adaptive depth × number of observed tables | Detected / changed | False alarms / unchanged | Mean off | Mean on | Random |
|---|---|---:|---:|---:|---:|---:|
| Stable | 0×18, 1×24, 2×42, 3×8, 6×2 | 144/144 | 0/94 | 1.613 | 1.613 | 1.613 |
| Shared reset | 0×18, 2×24, 4×50, 6×2 | 1,440/1,440 | 0/756 | 2.776 | 2.776 | 4.478 |

Fixed and adaptive minimum depths coincide for these tests. Zero means there is no legal two-change alternative. Means weight every enumerated world equally. For changed cases alone the respective off/on costs were 1.667 and 2.544. Random orders use 64 permutations per table with seed components y, 86710 and the reset indicator, excluding constants and redundant or complementary columns. Off minimizes uniform mean cost within the optimal worst-case limit. On uses the earlier positive Red Plenty weights for t from schedule-held-out changes given baseline agreement. Both retain every candidate. These are deterministic decisions with no calibrated probability claim. [Plans without reset](results/stable.json) · [Plans with reset](results/reset.json) · [All outcomes](results/check.json)

**Falsification.** Assuming stable permissions after a reset missed 402 of 1,440 changes and falsely flagged 472 of 756 unchanged cases. If the apparent replacement persists on smaller panels the follow-up is identical to a clean y and detection fell to zero. If group bits reset independently and fairly before each scalar, every query has probability one half of either answer for every grouping. By conditioning on each past transcript, even adaptive policies have identical transcript distributions.

### Unknown number of altered responses

We then allowed all 94 ordinary origins for every observed y. The 8,836 ordered pairs include equality. Stable measurements distinguished all 8,742 different pairs. With an arbitrary shared reset only a grouping difference is identifiable. All 8,080 such pairs were detected. The remaining 662 different pairs can arise from a baseline reset alone and cannot be separated from it.

| Target | Minimum adaptive depth × table count | Mean off | Mean on |
|---|---|---:|---:|
| Any table difference, stable | 4×84, 5×8, 7×2 | 1.6865 | 1.6969 |
| Group difference, shared reset | 4×30, 5×48, 7×16 | 2.7759 | 2.7868 |

Red Plenty slightly raised the uniform mean here. These are finite menu minima for the specified decisions. Neither the intervention nor the space of possible exceptions was discovered autonomously. [Plans](results/unrestricted.json) · [Checks](results/general_check.json)

## 2. Learning when the archive omits every mixed baseline

We reused the earlier sparse archive (mask 86201), keeping ten settings in which the three baseline bits agreed. The [implication learner](../exceptions/rules.py) retained only 30 of 94 legal quartet predictions. In each of 100 paired orders (seeds 86901–87000), a policy could query the 12 excluded settings anonymously. All orders use the same pool. We stored [chosen readings and rule IDs](results/choices.json) before [scoring](results/scores.json). The learner sees only selected values. The evaluator counts missing and extra predictions separately. Exact means both zero.

| Policy | Exact after first / 100 | Exact after 12 / 100 | Mean cost to stable recovery when successful |
|---|---:|---:|---:|
| Baselines only | 0 | 0 | — |
| Random five of nine | 0 | 5 | 36.00 |
| Maximize expected refutations, off and on | 12 | 89 | 24.44 |
| Three baselines then uncertain reciprocal pair, off and on | 19 | 92 | 23.26 |
| Three baselines then familiar reciprocal pair | 53 | 100 | 9.25 |
| All nine | 53 | 100 | 16.65 |
| Familiar pair with controls shifted by one setting | 12 | 0 | — |

The first directed policy scores all 126 five-cell choices. The matched test uses the historical frequency of baseline agreement to choose a pair and then checks both directions. With a mixed baseline it tests the two agreeing operations while the third differs. This design targeted a known failure. The mixer rejected the secondary predictor on the ten historical groups (loss 0.326099 versus 0.25). Both prior-dependent designs therefore fell back to uniform weights. The matched rule needs no mixer. Stable recovery is retrospective and cannot itself direct stopping.

### Stopping on visible evidence

Read all three baselines and then one direction of the familiar pair. Advance on a negative result. On a change measure the reverse direction and stop if it too changes. This recovered the missing 64 with no extras in all 100 intact orders at mean cost 8.40 and sample maximum 25. Six settings qualify and six fail after four readings. The exact random-order mean is 5 + 4 × 6/7 = 59/7 and the worst order costs 29. For a single uniform setting, a retrospective oracle knowing the finite pool requires a mean 52/12 readings to reject or obtain the explicit witness, versus 4.5 for the visible rule. Both have worst cost five. This does not establish a global minimum for learning from arbitrary archives. [Stop traces](results/stop.json)

### A good final prediction can hide bad evidence

We cyclically assigned the next setting's controls to each baseline block. On a positive candidate, the consistency check repeats the baseline for one tested operation and for the third operation in the controls' batch. Rollback discards earlier failed attempts from the fit and retains the original ten settings and the accepted observation.

| Shifted controls | Stopped | Correct at stop | Abstained | Mean readings, all orders |
|---|---:|---:|---:|---:|
| Neither safeguard | 76 | 23 | 24 | 28.63 |
| Rollback alone | 76 | 76 | 24 | 28.63 |
| Two repeats alone | 39 | 8 | 61 | 43.52 |
| Two repeats and rollback | 39 | 39 | 61 | 43.52 |

Rollback alone can give the correct catalogue using incompatible evidence. Across all 12 initial settings crossed with 22 possible donor settings, 72 of 84 apparent positives had incompatible baselines. No single repeated baseline excluded all 72. The two specified repeats did. In the mixed-only pool one tested baseline sufficed. With intact settings the combined check gave 100 correct stops at a mean of 10.40. It checks baseline compatibility under these rules and assumes the second batch is internally consistent. Matching source identity remains unverified. [Exhaustive audit and traces](results/guard.json)

## Boundaries and next test

- **Disproven in this experiment** — More measurements in a context that preserves the new grouping can recover its history. The random-order and Red Plenty comparisons also give no general advantage to the learned prior.
- **Goal** — Find a revealing intervention without being handed a removal that suspends the exception.
- **Where I stopped** — The existing generator supplies the paired channel. A persistent replacement and a clean system have exactly the same answers on that channel.
- **Clues toward a solution** — Shared resets preserve within-batch contrasts. Independent resets erase them. A second observable that predates or reverses the change would distinguish otherwise identical histories.
- **Likely unlock** — Blind the learner to which perturbations preserve ordinary relationships, score selection on new rule families and include cases with no identifying intervention. No biological system, trained ANN or language model was tested here.

## Reproduction

From the repository root in a disposable checkout with SAN dependencies, Python 3.12.16, NumPy 2.3.5 and a C++17 compiler. Replay rewrites the experimental files and verifies all 11 against the committed digest list. The PDF renderer additionally uses ReportLab. The run reproduced all file hashes, with 52 benchmark and 35 library tests passing.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd benchmarks/urhasa/grammar_one
nohup bash -eo pipefail -c '
bash paired/replay.sh
python -m unittest -q verify_grammar branch.tests sharing.tests sharing.test_sampler incomplete.audit incomplete.test_implications incomplete.test_witness exceptions.tests paired.tests
cd ../../..
python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py
' > /tmp/san-paired.log 2>&1
```

Regenerate the brief from grammar_one with `nohup bash -eo pipefail -c 'cd paired && python brief.py' > /tmp/san-paired-brief.log 2>&1`.
