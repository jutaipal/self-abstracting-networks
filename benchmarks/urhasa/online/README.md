# Learning the noise bound while buying measurements

Start with two finite binary descriptions, the operations available in
each, probe prices and a budget. There are **no initial readings, anchors
or archived pairs**. Every answer both tests possible translations and
contributes evidence about noise. A probe costs the same on its first
visit and on each repeat. The planner can leave money unused.

On two unknown unary Boolean tables, the third experiment for exact
translation depends on the first two readings. If the first operation
returns 0 on both inputs, the planner starts measuring the second
operation. If it returns 0 and 1 respectively, the planner repeats
the first reading. The second preference is narrow. The expected
coverage scores are 2.4524 for repeating and 2.4508 for a new question.

[Lean theory](../theory/Online.lean) · [Axiom audit](../theory/online_audit.txt) · [Implementation](../../../san/hasa/urhasa/online.py) · [Tests](../../../tests/test_urhasa_online.py) · [Protocol](PROTOCOL.md)

## Use the planner

From the repository root run the following Python example.

```python
from san.hasa.urhasa import Probe, Schema, UrHASA

queries = [Probe(side, symbol, (x,)) for side, symbol in
           (("left", "a"), ("right", "b")) for x in (0, 1)] + [Probe.pair(0)]
session = UrHASA.online(left=Schema(range(2), {"a": 1}),
                        right=Schema(range(2), {"b": 1}),
                        risk="1/10", error=0, budget=10, probes=queries)
first = session.decide()
assert first.action == "new" and first.experiment == queries[0]
assert first.repeat_cost + first.new_cost <= 10
step = session.observe(first.experiment, 0)
assert step.decide().experiment == queries[1]
for answer, choice in [(0, "new"), (1, "repeat")]:
    next_step = step.observe(queries[1], answer)
    assert next_step.decide().action == choice
    assert next_step.budget == 8
    print(next_step.noise, next_step.decide())
```

Use the returned experiment, feed back its measured answer with
`observe` and continue from the returned session. The parent is unchanged.
Any affordable menu entry can be chosen, even after a recommendation
to stop. `decide()` gives the next action, its probe, scores of stopping
and forcing each first probe, and the expected cost of each class over
the entire remaining policy. `None` means no affordable probe in that
class. The budget is hard on every path. The cost forecasts are averages.
`noise.bound` is the current upper count of **errors already made**.
`noise.upper_rate` bounds the common error probability. Neither is a
promise about the number of errors in an arbitrary future batch.

## Assumptions and theory

Agreement alone cannot distinguish a reproducible error from truth.
See the earlier [impossibility result](../theory/Calibration.lean).
This extension assumes a fixed true world and binary answers with
independent flips at one unknown rate $0 \le p \le 1/2$, conditional on
each chosen probe and the entire preceding history. State the acceptable
risk separately from the allowed translation error.

- `risk` is the probability budget for excluding the truth at **any**
  prefix, including the stopping time. Its default is 1/20. Zero retains
  every possible world and makes further purchases pointless here.
- `error` is the allowed fraction of inputs on which a complete translated
  expression may be wrong in any retained world. It defaults to zero.
  The score is the [fixed initial catalogue's coverage](../noise/README.md)
  across both directions. There is no reward for fitting the noise rate
  itself unless doing so helps translate.

**Likelihood test.** Enumerate every completion and bijection compatible
with the supplied schemas. At prefix length $n$ let $d_w$ count the answers
that contradict world $w$. Its likelihood is

$$L_n(w,p) = p^{d_w}(1-p)^{n-d_w}.$$

The planner's design law $Q$ gives all initial worlds equal weight and
integrates a uniform rate from zero to one half. These are modelling
choices. The likelihood under any fixed true world and rate is compared
to the same predictive mass $Q_n$ using a single risk budget $\alpha$.

$$S_n = \{w : \max_{0\le p\le 1/2} L_n(w,p) \ge \alpha Q_n\},
\qquad R_n = \max_{w \in S_n} d_w.$$

For $n>0$ the maximiser is $\min(d_w/n, 1/2)$. For the rate bound, find
the largest $p$ consistent with any world. The least-disagreeing world
has maximum likelihood at every allowed $p$. The code rounds its upper
endpoint outwards on a grid with spacing $2^{-20}$. At each prefix all
worlds are reconsidered. A discarded explanation can re-enter after a
surprising answer. Re-check `core` or `translate` on the current state.

**Why optional stopping works.** First crossings of the strict inequality
$L_n(w_*,p_*) < \alpha Q_n$ form disjoint subtrees. Summing their true
masses gives at most $\alpha$ times the sum of their design masses,
which is at most $\alpha$. The argument applies to the same adaptive
choice rule under both laws. Outside this event the true world, count and
rate are covered at every prefix. There is no separate risk debit for
each decision or expression. The argument holds for each fixed truth and
rate in the model, including rates unlike those typical under the design
law. The rate bound can remain at 1/2 on short noisy paths.

**Allocation rule.** Use the full predictive mass, including worlds
outside the current confidence set, for evaluating future answers.
This preserves additivity over the two children. With $h$ the sequence
of purchases and answers, $C_e(h)$ the current coverage and $b$ the
remaining budget, compute

$$V(h,b)=\max\left\{Q(h)C_e(h),
\max_{q:c_q\le b}\sum_{y=0}^1 V(h+(q,y),b-c_q)\right\}.$$

Divide by $Q(h)$ for expected coverage. Compare the best affordable
seen probe, the best unseen probe and stopping. Both continuations
may mix the two classes. On equal expected scores, minimise expected
expenditure, then use menu order. The expected proportion spent
on repeats follows by summing the masses of visits to previously
measured probes times their prices. It need not be chosen in advance.

The earlier [fixed-cap solver](../noise/README.md) optimised worst-case
coverage. Here the unknown rate can equal 1/2, so an answer can be
independent of the truth. A distribution-free guarantee of useful new
information would generally be impossible. The new optimality claim is
for **expected certified coverage under Q**, and depends on that law.
The rate bound and the translation certificates have the different,
uniform protection described above.

Lean's `anytime` proves the first-crossing mass inequality and
`count_bound` shows how profile domination protects the error count.
`single_budget` bounds combined repeat and new expenditure for any valid
tree. `dominates`, `attains`, `optimal` and `choose_class` characterise
optimal expected coverage and affordable first actions. Lean uses integer
masses on a finite tree, with additive design weights. Clearing
denominators covers rational laws. The same finite inequality extends
to real flip rates by continuity on a fixed tree. The profile calculation,
integer integration, rate bisection, tie-break and Python implementation
are checked separately. The data cannot establish the assumed channel.

## What the pilot found

[Budget curves](results/budget.tsv) · [Quota comparison](results/quotas.tsv) · [All trees and certificates](results/policies.json.gz) · [Hidden-world scores](results/worlds.tsv) · [Summary](results/summary.tsv)

Each language has one unary Boolean operation with both outputs unknown.
Each of four cells and one value pairing can be queried. The other pairing
is determined by bijectivity. There are 32 possible worlds. Every term
is represented by the identity, the native operation or its square, giving
six directed tasks. Two projections are always available. With tolerance
1/2, two more tasks are available immediately. These are tiny synthetic
descriptions. The results do not establish performance on larger systems.

The [independent solver](oracle.py) recomputed the scores from native
operation powers and signed answer counts. It integrated the likelihood
by polynomial expansion and matched all **44** budget, price and
tolerance combinations. At budget ten it checked each forced first
action and every branch, including early stops and terminal expressions.
At unit prices and risk 1/10 the results were as follows. Coverage is an
expectation under the stated design law, in tasks out of six.

| Allowed error e | Stop now | Best fixed batch | Best fixed spending split | Flexible policy | Mean new cost | Mean repeat cost | Mean unspent |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | 2.1696 | 2.2681 | 2.2681 | 3.250 | 2.293 | 4.457 |
| 1/2 | 4 | 4.2786 | 4.3738 | 4.3813 | 2.507 | 3.147 | 4.346 |

A fixed batch must select every probe before seeing answers. Across
the 44 rows, adaptation improved on that baseline ten times and tied
34 times. The best batch without repeats and the cyclic sweep earned
no additional coverage on this grid. The first possible gain came at
budget eight for exact translation and seven at tolerance 1/2. A fixed
batch tied at those thresholds. Increasing the price of the value
pairing to two left the ten-unit exact score unchanged. At tolerance
1/2 the adaptive score decreased from 4.3813 to 4.3787.

The [stronger comparison](quotas.py) fixes spending limits but lets the
planner adapt probe identities, order and stopping. Of all eleven integer
splits at unit prices, caps of **four new and six repeat units** were
best at both tolerances. The caps are ceilings. The policy rarely uses
both in full. Flexible allocation tied for exact translation and gained
only 0.00744 of six tasks at 1/2. The comparison supports adapting
probe selection here. Evidence for a benefit from moving money between
the two accounts is weak.

### What the noise estimates mean in practice

The planner can change its action before it can narrow the rate bound.
In the opening example, both answer pairs still permit zero to two
errors. If the first operation returns 0 and 1, and repeated readings
continue to agree, the chosen eight-reading path narrows the past error
bound to zero with a rate upper limit of about 0.476. Coverage rises
from two to four tasks. A bound of zero on the past and substantial
uncertainty about future noise are compatible.

For each of 32 hidden worlds, [the audit](run.py) integrated all answer
paths at five independent flip rates and one persistent-error control.
These give 768 world and policy rows across the four ten-unit policies.
The largest probability of excluding the true world at any prefix in
the independent grid was 1.3672% against the stated 10% limit. This is a
finite grid check. At 50% flips, exact valid coverage under unit prices
averaged just 2.008 tasks. An uninformative channel provides no reliable
basis for recovering the hidden mapping.

At 10% flips the following unit-price results average worlds uniformly.
Failure means at least one terminal translation exceeded e in hidden
truth. A persistent fault flips a given probe's answer once and then
repeats that same error. This violates the channel assumption.

| e | Error model | Mean new cost | Mean repeat cost | Mean valid tasks | Probability of any invalid translation |
|---|---|---:|---:|---:|---:|
| 0 | Independent | 3.250 | 3.077 | 2.511 | 0.022% |
| 0 | Persistent | 3.250 | 4.500 | 2.969 | 13.938% |
| 1/2 | Independent | 2.771 | 4.260 | 4.725 | 0.019% |
| 1/2 | Persistent | 3.125 | 6.250 | 5.625 | 9.725% |

Persistent faults can increase mean correct coverage while also making
false certification much more frequent. Agreement alone is poor
protection against this failure.

### Continuous risk check · 2 January 2027

The [follow-up audit](continuous.py) uses the four saved ten-unit
policies without refitting. It covers every independent flip probability
from zero through one half and all 32 hidden worlds. The joint event
includes exclusion of truth at any prefix, an error count or rate above
its reported upper bound, or any terminal translation exceeding e.

- The worst joint risk has supremum **1.8683%** (rounded), below the
  stated 10% risk budget.
- The largest probability of any invalid terminal translation was
  **7/512 = 1.3671875%** across both tolerances. For exact translation
  alone the continuous maximum was about **1.212865%**, above the
  five-point grid maximum of **1.171875%** for that same event.

For each halted answer path, pad the unused positions with all binary
suffixes. Conditional on exactly k flips among ten, all such strings
are equally probable. The fractions entering the event at each k are
the Bernstein coefficients of its probability polynomial. Split the
interval at each rate cutoff, so the event is fixed within each piece.
Rational subdivision then bounds each supremum to within 10⁻⁹, including
one-sided limits. The [128 saved rows](results/continuous.tsv) report
lower and upper endpoints as exact fractions. The check also reproduces
all 640 independent-channel grid values for invalid translations.
Shared, persistent faults remain outside this guarantee.

## Reproduction and limitations

[Theory](https://github.com/jutaipal/self-abstracting-networks/commit/d53732c397476273bc03ef406fdff4a273f771a4)
preceded [implementation and protocol](https://github.com/jutaipal/self-abstracting-networks/commit/02674dac22ae263da439eb276d9c613303c094a8)
and [initial results](https://github.com/jutaipal/self-abstracting-networks/commit/42d175799ab58e704486f04da82251e2db466359).
The earlier [UR-N02 baseline repair](https://github.com/jutaipal/self-abstracting-networks/commit/b9aa6a27d7737687513a4c18c912626028969224)
is separate. That pilot had 1,558 historical readings per panel. The
present pilot has none and uses different tasks.

Run from the repository root with Lean 4.16.0 in PATH or LEAN set to
its absolute binary path, Python 3.12.16 and NumPy 2.3.5.

```bash
nohup bash benchmarks/urhasa/online/replay.sh > online.log 2>&1 &
```

Seven Lean results and 76 focused tests passed. Exact enumeration replaces
sampling. Python hash seeds 1 and 713 gave identical results. The main
pilot with independent oracle took 18.28 and 16.97 seconds, peak RSS
130,292 and 130,440 KiB on Linux. The quota comparison added about
seven seconds. In the budget and quota files, divide the integer
coverage and expenditure columns by scale. In the per-world file divide
the accumulated outcome columns by denominator. Probe indices in the
policy file refer to a(0), a(1), b(0), b(1) and the partner of 0, in
that order. Action −1 stops. A live bit mask indexes worlds in lexicographic
order of the four truth-table values followed by the pairing bit.

**Goal.** Use the same budget to detect non-independent faults.
**Where this stops.** The current channel treats every binary reading
as conditionally independent with one shared rate. The solver starts
from the full simultaneous catalogue. It caps decision depth at 64 and
defaults to 100,000 cached states. The ten-unit all-unit-price exact
example already uses 53,834 states. Larger tasks can hit the existing
catalogue limits first. **Clues.** Identical answers from one instrument
cannot distinguish perfect reliability from a persistent fault.
**Likely unlock.** Offer a second independent measurement channel
with its own price and validate on held-out instruments. Compare against
repeating the same channel at exactly the same total cost.
