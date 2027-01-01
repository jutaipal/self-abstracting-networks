# Choosing experiments when the common language is uncertain

A missing operation value and an unknown correspondence need different
experiments. In one Boolean example, three measurements are available
and one future answer may be false. For exact translation, **measure the
missing row**. If one mistake in four inputs is acceptable, **ask which
value corresponds to 0**. In either case, repeat once and use the third
measurement to resolve a disagreement. The choice follows from how many
complete expressions each experiment makes translatable.

[Lean observation model](../theory/Uncertain.lean) · [Optimality](../theory/NoisePlan.lean) · [Repetition](../theory/Repeat.lean) · [Audit](../theory/noise_audit.txt) · [Implementation](../../../san/hasa/urhasa/noisy.py) · [Tests](../../../tests/test_urhasa_noisy.py)

## What is being maximised?

Declare the two finite carriers of equal size, operation symbols and
arities. Each side may have its own signature. A world consists of two
total operation tables and a bijection of values. Initially retain every
world that disagrees with at most $r$ observed outputs or value pairings.
Repeated measurements count separately. Omitted rows supply no evidence.
Inputs and symbol names are trusted. A world with $k$ mistakes left
survives answer $y$ to probe $q$ with allowance
$k' = k - [w(q) \ne y]$ exactly when $k' \ge 0$.
The allowance covers the **entire transcript**, including future answers.
There is no independence assumption or fitted noise probability.

For each requested arity and direction, evaluate terms simultaneously in
all surviving local completions. Two source terms form one task if they
agree on every input in every initial completion. Include projections.
Freeze these tasks at fit so the denominator stays fixed. Several tasks
can coincide after evidence arrives. Counts measure how many original
translation requests can now be answered, so 80 tasks need not denote 80
different Boolean functions in the true world.

For source task $s$, target syntax $t$ and world $w$ with value map $p$,
let $d_w(s,t)$ be the fraction of all input tuples $x$ on which
$p(s_w(x)) \ne t_w(p(x))$, using the inverse map for the reverse
direction. Given surviving worlds $V$, the score is

$$
C_e(V) = \sum_s [\exists t\ \forall w\in V,\ d_w(s,t) \le e].
$$

A single executable target expression must work in every live world.
Choosing a different translation after secretly seeing the true world
would overstate the result. Saturation starts from variables and constants
and closes under every native operation. Each table added has a witness.
Substitution preserves equality of simultaneous tables, so induction on
syntax gives a representative for every finite expression at convergence.
Keep one minimum-depth witness per profile. The same argument applies
after deleting worlds. Lean proves the sufficiency of such a catalogue
given soundness and completeness of its representatives. The Python code
that constructs the catalogue is tested separately.

Here $e$ is a per-expression worst-world **prediction tolerance**. For
$e>0$ the accepted set can fail to be closed under nesting. Lean exhibits
two operations each one error away from identity on three inputs whose
composition has two errors. The writer always certifies the entire term.
It can recognise a compound even when a child is ambiguous.

## Decision rule

For positive integer prices $c_q$, remaining budget $b$ and state $V$
including remaining allowances, the exact value is

$$
F(V,b) = \max\left(C_e(V),
\max_{q:c_q\le b}\ \min_{y:V_{q,y}\ne\varnothing}
 F(V_{q,y}, b-c_q)\right).
$$

Stop if no probe improves the guarantee. Otherwise choose an affordable
maximiser and follow the branch for the actual answer. An impossible
answer rejects the noise model. Lean's `optimal_iff` proves equivalence
with the existence of an affordable decision tree guaranteeing the
requested score. `choose_next` characterises all optimal first probes
when stopping is insufficient. This is a worst-case objective over a
specified menu. Expected utility would require more assumptions.

The implementation memoises this recursion. An answer leaving the entire
state unchanged makes that probe unnecessary, since the same continuation
can be used immediately with more money. Ties at each node favour lower
worst expenditure among the computed continuations, then menu order.
Children optimise their own remaining budgets. A policy can spend extra
on favourable branches with the same overall guarantee. To find the
cheapest cap giving a score, take the first budget attaining it on the
nondecreasing budget curve.

## Reproduce the example

```python
from itertools import product
from san.hasa.urhasa import Probe, Schema, UrHASA

xs = list(product(range(2), repeat=2))
left = [("a", x, y) for x, y in zip(xs[1:], (1, 1, 0))] * 2
right = [("b", x, y) for x, y in zip(xs, (1, 0, 0, 0))] * 4
right[0] = ("b", (0, 0), 0)  # one conflicting reading
menu = (Probe("left", "a", (0, 0)), Probe.pair(0), Probe("left", "a", (1, 0)))
for e, first, score in [(0, 0, 20), ("1/4", 1, 56)]:
    lab = UrHASA.noisy(left, right, left=Schema((0, 1), {"a": 2}),
                       right=Schema((0, 1), {"b": 2}), noise=2, error=e, arities=(2,))
    plan = lab.plan(3, menu)
    assert (lab.world_count, lab.task_count) == (4, 80)
    assert (plan.experiment, plan.guaranteed) == (menu[first], score)
    # Example answer. Follow the saved tree and update the evidence separately.
    child = lab.observe(plan.experiment, 1)
    follow = plan.after(1)
    assert follow.experiment == menu[first]
    certs = child.core(2, side="left")
    assert child.translate(certs[0].source, arity=2) == certs[0]
```

An omitted menu makes every native cell and left-to-right value query
available at unit cost. Pass `Probe.pair(0, cost=2)` to price a pairing
differently. Pass fractions or strings such as `"1/3"` for exact
boundaries. `translate` raises `Untranslated` when no uniform witness
meets the threshold. `observe` returns a new state, leaving its parent
available for replay. `Inconsistent` means all allowed worlds were
excluded. `DiscoveryLimit` means the solver could not establish completeness
within its enumeration or planner caps.

## Finite results

The [protocol](PROTOCOL.md) was committed with the implementation at
[0fcaf5a](https://github.com/jutaipal/self-abstracting-networks/commit/0fcaf5a04c5b2b828a7cb060bac0a836dc414c65)
after unit testing. The [observations and complete policy trees](results/plans.json.gz),
[scores](results/scores.tsv) and [summary](results/summary.json) were
recorded at [3e26a59](https://github.com/jutaipal/self-abstracting-networks/commit/3e26a5982cd98253e6452f856231a98fb2b1040a).
The [independent oracle](oracle.py) matched **1,574 of 1,574** policy
values. It enumerated complete interpretations and all feasible replies,
checked every returned branch for affordability and verified the syntax,
worst errors and completeness of the certified sets at the leaves.

Each entry below averages the guaranteed fraction of original tasks over
128 Boolean panels. The lowest possible score in a particular panel is
evaluated before averaging. The two hidden values of each omitted bit
gave equal scores. Only 64 distinct semantic evidence states occur.
There is no inference about an independent population of problems.

| Allowed error | Budget | Optimal adaptive | Best fixed batch | One-step greedy | Adaptive beats fixed | Adaptive beats greedy |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0–2 | 13.70% | 13.70% | 13.70% | 0 | 0 |
| 0 | 3–4 | 22.50% | 22.50% | 21.09% | 0 | 24 |
| 0 | 5 | 57.23% | 22.50% | 57.23% | 128 | 0 |
| 1/4 | 0–1 | 47.78% | 47.78% | 47.78% | 0 | 0 |
| 1/4 | 2 | 49.03% | 49.03% | 49.03% | 0 | 0 |
| 1/4 | 3 | 70.89% | 70.89% | 55.54% | 0 | 96 |
| 1/4 | 4 | 70.89% | 70.89% | 57.11% | 0 | 64 |
| 1/4 | 5 | 79.82% | 70.89% | 79.82% | 80 | 0 |

The adaptive advantage over a fixed batch emerged **only at five** in
this grid. Greedy tied the optimum at that budget. The benefit of planning
ahead was clearest at three with tolerance 1/4. No Boolean panel guarantees
every task, even when the remaining interpretation can be identified.
A gate paired with a more expressive gate can lack a reverse translation.

**Why five?** Each Boolean panel has two unknown bits, the left row and
the value map. After accounting for the initial contradiction, one false
answer remains possible. Measure each unknown twice. A disagreement
locates the only corrupted pair, which needs one more measurement. A
batch fixed in advance must cover a possible disagreement in either pair.
The follow-up [Lean example](../theory/Repeat.lean) proves that four
adaptive measurements cannot identify both bits, five adaptive suffice,
every fixed batch of at most five fails and a batch of six works. This
proof concerns identification of both bits. Some language tasks can be
answered without identifying either.

**Example and prices.** With row 00 missing in the NAND to NOR example,
exact coverage goes from 4/80 to 20/80 at budget three and 68/80 at five.
At error 1/4 it goes from 22/80 to 56/80 at three and 76/80 at five.
Restricting the three unit-cost measurements to a single probe gives
20 exact translations for the missing row versus 8 for the pairing.
At 1/4 it gives 40 versus 56. When the pairing costs two, budget three
favours the missing row even at error 1/4, giving 40/80. At budget seven the optimal adaptive
policy reaches 76/80, the best fixed batch 56/80 and greedy 40/80.

**Negative results and assumptions.** In the three-state unary stress
test, four probes could guarantee only the two projections out of 16
tasks, at either tolerance. Supplying exact term equivalence
(`require_bridge=True`) reduces 486 worlds to 20. Under this stronger
assumption the adaptive score goes from 6/16 to 16/16 at budget four,
while fixed and greedy stay at 6/16. This is a conditional result.
The prior changes the admissible completions and can change the
catalogue. It is disabled by default. On fully observed NAND and NOR,
deliberately swapping both exact anchors outside the allowed noise
produced 24 wrong certificates out of 32 against the hidden identity
map, versus 0/32 with correct grounding. Internally contradictory exact
anchors were rejected. A coherent false premise can pass all checks.

## Reproduction and limits

From the repository root with Lean 4.16.0 on PATH or `LEAN` set to the
absolute binary path, Python 3.12.16 and NumPy 2.3.5, run

```bash
nohup bash benchmarks/urhasa/noise/replay.sh > noise-replay.log 2>&1 &
```

The audit covers 25 public results, with no unapproved axioms. The
65 focused unit and regression tests include the simultaneous profile
regression [UR-N01](../../../BUGS.md#ur-n01--evaluating-a-profile-across-completions).
The numerical run used seed 91501. Two runs with Python hash seeds
1 and 713 produced byte-identical JSON, compressed traces and TSV.
On Linux the single-process pilot including the independent checks took
21.35 and 22.51 seconds with peak RSS 189,268 and 179,968 KiB. The
Lean audit and unit tests are separate. Each trace records the evidence,
priced probes, root worlds, remaining allowances, all intermediate
choices, feasible answers, terminal certificates and best fixed batches.
Probe indices refer to the local menu. No hidden table completion, true
pairing or test expression is used to choose the actions.

**Goal.** Preserve certified coverage and first decisions on larger
incomplete languages. **Where this stops.** The current solver enumerates
joint completions, bijections and simultaneous operation profiles. It
caps the carrier at ten values, candidate combinations at 50,000,
recursion depth at 128 and planner states at 100,000 by default. Closure
and comparison limits can bind much earlier. The budget prices laboratory
answers only. Computational cost is separate.

**Clue.** Many states differ in remaining noise allowance yet have the
same current coverage. They can have different future values. **Likely
unlock.** Represent indistinguishable completions symbolically, retaining
their response predictions and allowances. Require the same full
certificates and minimax values on these traces before substituting a
faster solver. For continuous errors or unknown contamination rates a
different observation model needs its own calibration and validation.
