# How soon does a useful answer arrive, and how long does it hold?

The experimental search and the answer people rely on can move at different speeds.
Let specialists keep generating hypotheses. Spend scarce time on observations likely
to reduce consequential errors early. Keep an identifiable, reversible answer in use
while its replacements are tested. This is a research option in `san.hasa`. The
existing search, Tier 0 acceptance and default report fields retain their behavior.

## What the small tests found

These are constructed 14-day examples. The calendar and release tests isolate
different decisions. Days are simulated. No estimate of actual laboratory or
scientific throughput follows from these numbers.

| Decision | Outcome with the original comparator | Outcome with the new option |
|---|---|---|
| Equal spend, reliable forecasts | Terminal planner bought one result on day 12. Mean integrated MSE 11.730, final MSE 0.063 | Two results on days 1 and 2. Integrated MSE 3.593, final MSE 0.192. With one slot, 3.725 and day 3 |
| Overconfident fast sources | 11.730 MSE-days | 18.074 MSE-days. The planner lost on both area and final error |
| Misleading confirmation, 256 fresh groups per challenge | Following each accepted proposal reached tolerance on day 3 and then relapsed in 16/16 seeds | Both fresh paired policies reached it on day 3 and held it in 16/16. The evidence threshold had no extra benefit here |
| Aligned, eight groups per challenge | Immediate and point policies both sustained tolerance from day 7 | The default anytime test made zero releases. Even the tighter paired bound in the follow-up missed tolerance in 16/16 |
| Already correct, alternating challengers | Immediate releases caused four relapses. The final value hid all four | Anytime and frozen both had zero relapses. The point policy averaged 0.81 |
| Optimum changes on day 7 | Immediate releases spent five days above tolerance | Anytime and frozen stayed outside for all seven remaining days. Point spent 2.81 days outside on average and finished within tolerance on 10/16 seeds |

The stationary example deliberately places the tolerance between two very similar
risks, 0.050 and 0.051125. Four crossings cost only 0.0045 normalized loss-days.
A count of reversals alone can greatly exaggerate their importance.
Freezing also wins on stability in the permuted example while keeping catastrophic
frequency at 100%. Always report magnitude and tails.

## Calendar objective

For a released answer with population loss R(t) on a specified target distribution,
record the integral of R(t) over [0,H), time above a target, first entry, exits and
last entry lasting to H. `score_trajectory` uses piecewise constant risks. Include
environmental changes even when no release occurs. A missing sustained entry is a
failure. Entry times are conditional on entry in the summary tables.

For two independent options of equal cost, expected permanent gains g and completion
times t, prefer the larger (H − t + τ)g for t ≤ H. This follows by integrating
the step decrease and adding τ equivalent days at the terminal risk. A second quick
experiment can be worth buying even when a single slow one is more precise.
For a batch S, use the sum over completions with gains recomputed **conditionally**
on the earlier observations' forecast covariance. Subtract the score for waiting
for in-flight experiments alone. The calendar enumerates all budget-feasible subsets
of the offered batches within the available slots, subject to an explicit search
limit. This proves optimality only for that immediate menu and forecast.

```python
from san.hasa import ExperimentCalendar, RivalQuestion

# head and diagnostics are the usual ExperimentalDirectionHead and diagnostics.
question = RivalQuestion("case 11", 0., 1., .2, ("a", "b"), weight=.01)
calendar = ExperimentCalendar(horizon_days=14, slots=2, questions=(question,))
plan = calendar.plan(head, diagnostics, budget_usd=2)
```

Alternatively pass `future_calendar=calendar` alongside `future_direction_head` and
`future_budget_usd` to `HASAOrchestrator`. Read `report.future_directions["calendar_plan"]`.
The legacy budget plan remains visible for comparison. Choose **one** plan.

- One batch per source, one slot per batch. Set `units` for predeclared batch sizes.
  Set `pending_days` for paid, unfinished jobs, which occupy slots. Replan after
  completions with updated observed sources, time, menu and unspent money.
  Include collection, analysis and release latency in cycle times when relevant.
- The head's goal variance mode forecasts squared-error reduction under a calibrated
  linear Gaussian model. Information gains in bits are proxies. Overlapping loadings
  share a covariance update. Correlated measurement noise, capacity dependencies and
  uncertain delays need a richer model.
- If two scalar rivals differ by more than twice the allowed absolute error, no
  single scalar can meet both tolerances by the triangle inequality. An optional
  priority for testing that disagreement is paid once, at first coverage. Use only
  incremental value beyond the head's gain, in matching units. Coverage does not
  establish which rival is right. The unit tests cover this option. The pilot uses
  no bonuses.

## Release policy

```python
from san.hasa import StableRelease

live = StableRelease("v1", target=.05, catastrophic=.075)  # one per campaign
# Freeze models. verdict comes from Tier0Gatekeeper.evaluate_and_gate.
if verdict.accepted:
    live.begin(verdict, against=live.live)
    # Only now collect independent matched groups for this comparison.
    ids, old, new = fresh_audit(live.live, verdict.proposal_name)
    decision = live.review(candidate=verdict.proposal_name, against=live.live,
                           group_ids=ids, incumbent_loss=old, candidate_loss=new)
    # Continue with fresh groups for the same open pair or call live.close().
```

Keep a different tracker with `policy="point"` for provisional recommendations
where delay is costly and reversals cheap. It requires lower current mean loss and
no increase in current catastrophic frequency. It has **no** false-promotion
guarantee. The default `"anytime"` policy also requires accumulating evidence.
Neither policy limits which hypotheses may be explored.

One group is one independent audit unit, with a prespecified loss in [0,1].
Names must identify immutable versions. The caller owns checkpoints, prediction
alignment, data separation and persistence of the campaign. Keep training,
screen, confirmation, audit and held-out evaluation disjoint by independent origin.
The tracker rejects repeated group IDs in that instance, but cannot detect renamed
observations, hidden dependence, refitted models or fabricated verdicts.
It never publishes or loads a checkpoint.

For comparison j, let D be incumbent loss minus challenger loss. Before looking
at any data fix a bound b in (0,1] valid for |D| throughout this comparison.
For each λ in {0.05, 0.25, 0.50, 0.90}, multiply 1 + λD/b over fresh groups.
Under the null E[D | all previous information] ≤ 0 each factor is nonnegative with
conditional expectation ≤ 1. The equally weighted average of the four products
is therefore a nonnegative supermartingale starting at one. The existing
`UniversalVilleSwitch` accumulates these products in log space. By Ville's
inequality, the probability of ever crossing j(j+1)/α under that null is at most
α/[j(j+1)]. Summing this telescoping budget bounds the probability of any such
false promotion by α for a campaign, including adaptively chosen comparisons
satisfying the conditional null. Current batch checks can only remove crossings.

This controls an error in a comparison. It cannot guarantee low absolute risk,
a population tail bound, or recovery from a changed process. The monitor's
`needs_review` or a fresh `monitor` alarm should trigger investigation. Close
stale comparisons after drift, retain spent error and used IDs, and test a
new challenger or an archived checkpoint on fresh data. No evidence is transferred
between different pairs. Do not reset the campaign to get a fresh error budget.

## Reproduce and challenge

From the repository root with Python 3.12 and NumPy 2.3.5, run the following.

```sh
nohup env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_hasa_anytime.py' -v </dev/null > /tmp/hasa-check.log 2>&1
nohup env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 benchmarks/hasa_anytime/replay.py </dev/null > /tmp/hasa-replay.log 2>&1
nohup env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 benchmarks/hasa_anytime/followup.py </dev/null > /tmp/hasa-followup.log 2>&1
```

- [Initial mission](MISSION.md), seeds 78001–78016. [Configuration](config.json),
  [planning](plan.csv), [release](release.csv), [summary](LEADERBOARD.tsv).
  The scalar normal prior has unit variance. Fast measurements have forecast
  precision 2 each, slow precision 15. The stress case lowers true fast precision
  to 0.25, leaving the estimator overconfident. Each seed averages 512 worlds.
  The exact calibrated expected areas are 12 + 2/16 for the slow choice and
  1 + 1/3 + 12/5 for the parallel choice. The comparison charges two money units
  in both arms. Most of the improvement comes from buying different observations.
- [Follow-up](FOLLOWUP.md), seeds 79001–79016. [Scale](scale.csv),
  [alternation](jitter.csv), [summary](followup.tsv). For absolute error divided
  by two and inputs in {−1,1}, half the sum of absolute coefficient changes
  bounds the loss difference. This tightened bound recovered day-7 entry on
  aligned full audits, compared with day 8 on average for the unit bound.
  The null control permutes audit and assessment outcomes separately, leaving
  development intact. It tests transfer failure, not the null of the entire search.
- Both release experiments use the actual Tier 0 gate and fixed synthetic proposals.
  The comparator that immediately adopts accepted proposals is an evaluation
  policy. HASA does not automatically deploy its internal champion. Each fresh-data
  policy sees the same audit batches, one per accepted challenge. Immediate and
  frozen policies use zero audit groups. The 256-group arms cost 1,280 groups per
  run, the tiny arms 40. Scoring uses a separate 2,048-row panel after decisions.
  Jitter instead uses exact deployment risk after decisions and 64 groups per
  accepted challenge (576 total). Nine of twelve proposals passed Tier 0.
  Only the planning experiment charges time for measurements. Audit costs are
  counted separately and no audit delay is simulated.

## What to test next

A changed optimum and a stationary one can produce identical past observations.
If their new optimal answers differ by more than twice tolerance, any unchanged
answer must fail in at least one world. Continuing to measure is essential.
Test a fixed fraction of the calendar reserved for independent sentinel samples,
then allocate additional audits when their expected reduction in loss-days justifies
the delay. Compare against freezing, the paired point policy and pooled evidence
for the **same** frozen pair under a common total budget. Treat drift detection,
unknown delays and the joint planning/release loop as untested.

Related work includes [Snoek, Larochelle and Adams on cost and parallel
experiments](https://arxiv.org/abs/1206.2944) and [Waudby-Smith and Ramdas on
betting for bounded means](https://arxiv.org/abs/2010.09686).
