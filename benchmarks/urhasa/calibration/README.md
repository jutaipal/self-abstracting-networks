# When should urHASA repeat a measurement?

**An error ceiling cannot be identified from agreement alone.** A hundred
identical readings can be a hundred correct answers or a hundred copies
of a systematic error. With a stable source of independent repeats,
urHASA can estimate a predictive upper bound for a specified number of
future and current readings. It then compares the best repeat, the best
new question and stopping by their guaranteed translation coverage.

[Calibration proof](../theory/Calibration.lean) · [Decision proof](../theory/RepeatChoice.lean) · [Lean audit](../theory/calibration_audit.txt) · [API](../../../san/hasa/urhasa/calibrated.py) · [Tests](../../../tests/test_urhasa_calibrated.py)

## Inputs and assumptions

Each historical pair contains two independent readings of the same
stable quantity. The underlying answer is hidden. Historical records are
separate from the current panel. They are never counted as evidence for
an operation table. Keep their acquisition order and form disjoint blocks
before inspecting outcomes. A block contains H pairs, where H covers all
current observations, anchors and the maximum number of purchases under
the budget. Initial observations are included because the cap must also
cover incorrect readings already present. Positive integer prices give
at most floor(budget / lowest price) new answers.

Two tolerances play different roles.

- **risk** controls the marginal probability that the entire transcript
  contains more corruptions than predicted. The default is 1/20.
- **error** is the allowed fraction of wrong inputs in a *single complete
  translation* in each surviving world. The default is zero. Coverage uses
  the fixed initial catalogue in both directions from the
  [noisy solver](../noise/README.md).

The sampling assumption is that the true H-step error count can be
coupled below a held-out disagreement count that is exchangeable with
the historical block counts. Early stopping uses a prefix of this
horizon. One sufficient model has independent errors across measurements,
the same error probability p for every possible probe including pairings,
and the true answer at least as likely as any other single answer. Given
independent copies with answer probabilities q, the disagreement
probability is 1 − Σ q². Since Σ q² ≤ max q = 1 − p, disagreements
stochastically dominate errors. For binary symmetric noise this probability
is 2p(1 − p). Independent uniforms can therefore couple each error indicator
below a disagreement indicator. Homogeneous p keeps this argument valid
when probes are selected adaptively. Stationarity of an average error
rate over an unrelated mix of probes would be insufficient.

In particular, nothing here identifies the rate of reproducible bias.
Copies sharing a preprocessing error, changes of instrument, nonmodal
truth or a planner that selectively visits noisier probes can invalidate
calibration. Fitting the calibration model to the same readings used to
select a favourable archive can also invalidate the guarantee.

## Why the bound works

For m full blocks, let D be their disagreement counts and take
k = ceil((m + 1)(1 − risk)). Use the kth smallest count as the ceiling,
or H when k exceeds m. The incomplete tail is reported and ignored.
With zero risk the procedure always allows H. Without enough repeats the
worst-case model allows any observation to be wrong and no probe can
guarantee additional coverage. This fallback can exceed enumeration
limits on large languages.

For a held-out count to exceed this ceiling, at least k other counts must
be strictly smaller. Among m+1 exchangeable positions, at most m+1−k
positions satisfy that condition, including when scores tie. Hence the
marginal probability of exceeding the ceiling is at most
(m+1−k)/(m+1). The guarantee averages over the random calibration data
and new measurements. It does not attach that probability to a
particular observed archive. Use one cap for all prefixes. A new fit
after every answer would require a different statistical argument.

Lean proves the sharp deterministic upper-bound criterion and the
all-agree counterexample, the modal-weight inequality for integer
weights, the rank and failure implications, the exceptional-position
count and survival of every prefix under the bound. The move from counts
to probabilities above assumes the stated sampling model. Lean does
not establish that any particular dataset satisfies it.

## Decision rule and execution

A physical probe is identified by side, symbol and arguments, independently
of its current price. Queries already measured in the current panel,
including its anchors, count as repeats. For each affordable first probe,
take the minimum over its feasible replies of the optimal remaining
coverage with that price subtracted. All later moves may freely mix new
queries and repeats. Compare the maxima for the two classes with the
current coverage. Stop if neither increases it. If both improve equally,
the local expenditure and menu order break ties. A score of `None`
means there is no affordable candidate in that class. The Lean results
`best_iff` and `split` show why these comparisons suffice. The Python
implementation uses the same cached search for the policy and all forced
first probes.

Run this example from the repository root. The only hidden quantity
accessed here is an actual answer after buying the measurement.

```python
import gzip
import json
from san.hasa.urhasa import Probe, Schema, UrHASA

with gzip.open("benchmarks/urhasa/calibration/results/audit.json.gz") as f:
    panel = next(r for r in json.load(f) if r["panel"] == "91871-2-0")
queries = (Probe("left", "a", (0, 0)), Probe.pair(0))
run = UrHASA.calibrated(*panel["observations"], pairs=panel["pairs"],
                       left=Schema(range(2), {"a": 2}), right=Schema(range(2), {"b": 2}),
                       risk="1/10", error="1/4", budget=5, arities=(2,), probes=queries)
assert run.calibration.bound == 1
decision = run.decide()
if decision.policy.experiment is not None:
    answer = 0  # example reading
    child = run.observe(decision.policy.experiment, answer)
    assert child.calibration is run.calibration
    assert child.decide().policy.guaranteed == decision.policy.after(answer).guaranteed
```

Call `run.lab.translate` to obtain certified syntax or `run.lab.core` for
the entire covered set. `spent_range` is the range of errors already
incurred among surviving worlds. `Inconsistent` signals that no model
remains under the inferred bound and priors. The API never silently
widens the allowance. A coherent but wrong explanation can survive a
miscalibrated bound, so absence of an exception is insufficient evidence
of correctness.

## Tests with hidden truth

[Protocol](PROTOCOL.md) · [Simulation](run.py) · [Scores](results/scores.tsv) · [Summary](results/summary.json) · [Raw observations, actions, certificates and keys](results/audit.json.gz)

The 96 simulated Boolean panels each supplied 36 current readings and
up to five new purchases. There were **1,558 archived readings per
panel** (19 × 41 pairs), treated as sunk cost. The pilot tests the use
of pre-existing historical records. It does not show that collecting
this archive from scratch would be economical on a five-unit budget.
Initial conditions, future random errors and calibration draws are
separate. The planner never gets the hidden table completion, pairing,
noise rate or error stream. We set risk to 1/10 before looking at the
data. The 41-reading horizon and its cap were frozen even for smaller
sub-budgets. The production API takes the budget at fit time, so a new
fit with a shorter horizon can block the same archive differently.

| Flip probability | Panels | Cap 0 | Cap 1 | Cap 2 | Cap 3 | Cap 4 | Cap exceeded |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 32 | 18 | 14 | 0 | 0 | 0 | 0 |
| 0.006 | 32 | 0 | 17 | 13 | 2 | 0 | 0 |
| 0.011 | 32 | 0 | 2 | 16 | 13 | 1 | 1 |

Panel `91873-13-0` had two initial errors and an estimated cap of one.
The contradictory readings rejected every world. We retained the case
in the calibration denominator. On the other 95 panels, the planner
matched the [independent exhaustive oracle](../noise/oracle.py) on
**3,420** policies including every feasible response path, first-probe
score, spending constraint and terminal certificate. In the separate
unit-price deployment audit at budget five, 4,051 emitted translations
across 190 runs had zero errors above the allowed tolerance against
hidden truth. These are repeated tasks, not independent trials.

With both probes priced at one and positive budgets, **44** rows
strictly favoured a repeat and **98** strictly favoured a new question.
Another 354 tied above the stopping score. On 454 rows neither choice
could guarantee an improvement. Here are the counts for exact translation.

| Budget | Repeat better | New better | Both improve equally | Stop | Mean guaranteed coverage |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 17 | 0 | 78 | 21.71% |
| 2 | 18 | 0 | 19 | 58 | 24.73% |
| 3 | 0 | 4 | 40 | 51 | 29.15% |
| 4 | 11 | 0 | 53 | 31 | 39.36% |
| 5 | 0 | 2 | 64 | 29 | 39.54% |

With two prices equal to one and tolerance 1/4, panel `91871-2-0`
at budget two starts at 22/40 tasks. A repeat guarantees 30/40 and a new
pairing guarantees 27/40. Raising only the repeat price to two changes
its score to 22/40 and makes the pairing strictly preferable. Across all
prices and budgets, the planner improved on one-step greedy on 235/3,420
rows. The remaining rows tied. These counts overlap across budgets,
tolerances and prices. They are descriptive. A single experiment may
cost more than a repeat or convey less information depending on the
problem. The pilot supplies no general rule based on budget parity.

## Exact calibration test and negative controls

[Exact calculation](exact.py) · [All 90 configurations](results/risk.tsv)

For independent binary flips of probability p, the number of errors W
in H future readings has a binomial distribution with parameters H and p.
Each historical disagreement count D has parameters H and 2p(1−p).
Conditional on W = w, the probability of a miss is the probability of at
least k successes in m trials of probability P(D < w). Summing over w
integrates over both the archive and the future block. The code uses
rational arithmetic until export. At risk 1/10 the largest marginal miss
probability on the specified grid was 7.8504% (H = 41, m = 9, p = 1/2).

At H = 10, m = 19 and p = 1/10, the predicted bound failed 0.8374% of
the time under the independent model. If both copies always share their
error, the archive shows perfect agreement and the predicted bound is
zero. It fails with probability 1 − 0.9¹⁰ = 65.13%. An exactly clean
archive followed by a change to 10% noise gives the same failure rate.
The corrected [minimum-disagreement baseline](../../../BUGS.md#ur-n02--minimum-disagreement-comparison)
exceeded the 10% risk target in 52/90 settings. Its failure probability
in the same ten-reading example was 62.80%. With no historical blocks both
rules use the full horizon. A separate survival calculation verifies all
90 baseline values exactly.

## Reproduction and remaining limits

The [Lean results](https://github.com/jutaipal/self-abstracting-networks/commit/c9b93dce8f332e9c0f8aaf776e0341f1b259291e)
precede [implementation and protocol](https://github.com/jutaipal/self-abstracting-networks/commit/e2f09854787b73a4a30468f9665945dce1af6e1d)
and [policy results](https://github.com/jutaipal/self-abstracting-networks/commit/8903adafd6cb3736dded3fb3d0eb94f4a3fb41ad).
From the repository root, with Lean 4.16.0 on PATH (or an absolute
binary path in LEAN), Python 3.12.16 and NumPy 2.3.5, run

```bash
nohup bash benchmarks/urhasa/calibration/replay.sh > calibration.log 2>&1 &
```

Ten Lean results passed an axiom audit and 71 focused tests passed,
including an independent enumeration of all 81 four-score sequences
at four rank thresholds. Two single-process runs with Python hash seeds
1 and 713 matched byte for byte. The policy benchmark including the
oracle took 36.53 and 32.75 seconds with peak RSS 68,640 and 68,156 KiB
on Linux, excluding compilation, unit tests and the probability grid.
The previous noisy solver's 1,574 policy outputs also replayed unchanged.

**Goal.** Robustly choose measurements without a large historical archive.
**Where this stops.** Calibration pairs are already available, and the
current panel can spend its fixed budget only on learning the common
language. The solver cannot infer a universal upper bound, detect a
stable common bias from repeats alone or optimise the acquisition cost
of building a new archive. **Clues.** A marginal 10% rank guarantee
requires at least nine full reference blocks for a ceiling below H.
**Likely unlock.** Introduce independent validation channels and test
whether the value of paying for a reference measurement exceeds its
opportunity cost. Compare under a total budget including references
and withhold complete instruments to test drift.
