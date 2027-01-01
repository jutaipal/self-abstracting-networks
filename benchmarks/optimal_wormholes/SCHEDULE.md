# How often should a single problem pay to check progress?

**The 55 losses persisted.** Choosing the checkpoint positions to minimise worst-case delay reduced the delay from 25.62 to 9.00 work units on average against a matched doubling schedule. Paid compression got worse. At half a bit per work unit, the previous controller lost to immediate literals on 55 of 162 cases. The new controller kept those 55 losses and introduced 48. The old controller remains available and unchanged.

[Protocol](SCHEDULE_PROTOCOL.md) · [Schedule proof](Checkpoint.lean) · [Live optimiser](ScheduleLive.lean) · [Economic theorem](ScheduleEconomic.lean) · [Paired failures](schedule_results/failures.tsv) · [Diagnosis](schedule_results/diagnosis.tsv) · [Verification](schedule_results/verification.txt)

Two different questions matter. How promptly can a paid controller notice that it should stop, regardless of which probe produced that signal? How much total economic loss can it guarantee against a fully informed observer? We derived separate optima and tested the difference.

## Optimal monitoring of a data-dependent horizon

Use the same nested grammar, reverse depth-first traversal, storage rent and pointwise error $e$ as [the single-problem proof](SINGLE.md). No historical trace, fitted predictor or failure label enters the controller. The work price $p/q$ and the robustness criteria are explicit choices. A probe costs two work units. A checkpoint costs one. Every block is prepaid even if the frontier closes early.

For $n$ rows the default deployment reserve is $5n$, from the proven bounds on constructed and retained definitions. The same reserve applies to every schedule and to the atomic reference. This keeps the visited states comparable. It can leave usable work on the table at tight budgets. The literal fallback requires only $2n$ for reading and deployment. Let $W$ be the remaining work after reading and reserving deployment.

The raw model has value $v=qL+pD$, with wire size including rent $L$ and deployment $D$. A paid pass counts rows forced to remain literal because some coordinate is more than $e$ below its anchor. This gives the [certified floor](SingleFloor.lean) $F$. The gap $G=v-F$ bounds possible improvement. A version without the scan uses the weaker bound with zero forced rows.

### First choose exposure, then place checks

We fixed the ordering of objectives before testing. The first objective maximises the number $H$ of probes justifiable **as one investment** under the previous single-purchase condition. With setup work $S$ already debited, for positive work price the two conditions are

$$
S+1+2H\le W,\qquad G>pS+2p(1+2H).
$$

At zero price only affordability matters. [`horizon_iff` and `design`](ScheduleLive.lean) prove the maximal integer solution. An unaffordable or declined horizon is zero. This is a choice of exposure criterion. It does not guarantee that searching this far will minimise mean loss.

Among all positive integer partitions $k_1+\cdots+k_m=H$ with $m+2H+S\le W$, the next objective is to minimise the worst delay in honouring a signal that could arrive **after any probe**. The observer in this comparison checks progress for free. In block $j$, the first probe gives the largest overhead, since the remaining $k_j-1$ probes are prepaid and all $j$ decisions have been charged. Thus

$$
R=\max_j\{j+2(k_j-1)\}.
$$

The total worst excess over the observer includes $S+R$. Setup is common to the partitions of this horizon. [`upper` and `attained`](Checkpoint.lean) prove the maximum is exact. A trial allowance $r$ permits at most $1+\lfloor(r-j)/2\rfloor$ probes in slot $j\le r$. Summing those capacities for at most $M$ checks gives

$$
K(M,r)=T(r)-T(\max(0,r-M)),\qquad T(r)=\lfloor(r+1)^2/4\rfloor.
$$

Take the smallest $r$ with $K(M,r)\ge H$, then the fewest checks attaining it. Fill earlier blocks to capacity and shorten the last one. [`chosen`](CheckpointCount.lean) proves both optima. The solver generates one length at a time. The validity of this delay bound concerns the planned horizon. A voluntary earlier stop may miss a later improvement altogether.

### What the solver pays

The input read includes a size-only eligibility test. It gives a coarse horizon $H_0$ before setup. If an initial purchase is possible, the data pass costs $n+1$ units including its decision. A scan ending in immediate rejection still pays that fee. To avoid estimating planning cost from the answer it is trying to compute, the controller uses $f=1+\lfloor\log_2(2H_0)\rfloor$ rounds for each of two binary searches when $H_0>0$. Each round costs one arithmetic unit for midpoint, closed-form capacity and comparison. The live schedule reserves $2f$ units for finding the delay and check count. These charges are abstract, with no claim about wall time or arithmetic on unbounded integers. The controller also pays for each block decision. No binary search is run on an empty refined horizon.

The greedy block lengths are nonincreasing. The earlier shortcut for increasing block prices no longer applies. For scaled block prices $c_1,\ldots,c_m$, past regret $A$ and current gap $G$, [`extremes` and `threshold`](CheckpointGame.lean) prove the minimax continuation test for the remaining schedule

$$
A+\sum_j c_j < G-c_1.
$$

It is reevaluated after every observed improvement or plateau. The sum needs only the remaining number of checks and probes. This continuation test still compares against the chosen checks. Separate evaluation therefore considers every probe, including the probes inside a prepaid block. [`safe`](ScheduleLive.lean) proves the hard budget, grammar, capacity and error invariants through the earlier `Good` predicate.

## Direct economic regret against an independent oracle

An unrestricted deterministic worst-case objective has a sharp limitation. Fix $N$ atomic probes in advance. Allow every nonincreasing model value trajectory from $v$ down to at least $F$. The comparator can stop after any probe, pays $u$ per probe and has free checks. Let $a$ be the smallest extra bill to buy the full horizon in a single block. For $N>0$ the exact minimax **additive paid regret** is

$$
\min\{\max(0,v-F-u),\,uN+a\},
$$

where the full-horizon option is omitted if unaffordable. At $N=0$ regret is zero.

* On a no-gain path any deterministic procedure stops at some $k$. If $k<N$, the entire gain could arrive at $k+1$. The common prefix forces the same decision. Its regret is at least the immediate-stop bound, even before any extra fees.
* If $k=N$, an entirely flat trajectory costs at least the full bill relative to immediate output. One prepaid block attains this bound. Choose the cheaper of those two guarantees.

[`lower_bound`, `achieved` and `minimax`](ScheduleEconomic.lean) prove the result even for procedures allowed to adapt to previous observations. This second analysis followed the negative primary result. It uses the coarse bound available at input read and the cheapest one-block fee. It does not require the expensive schedule optimiser. At $B=2048$ and the half-bit price, the minimax choice is literal output whether $N$ is 1,012 free-check probes or 1,011 probes allowing a final paid check. That eliminates every strict loss by giving up **all 105 previous wins**. The interval uncertainty class includes jumps that a particular grammar may rule out. Shrinking that class using cheap evidence is an open problem.

## Paired test

[Raw grid](schedule_results/grid.tsv) · [Full comparison](schedule_results/comparison.tsv) · [Boundary cases](schedule_results/examples.tsv) · [Exhaustive schedule checks](schedule_results/partitions.tsv)

Each row below averages over the same 81 words and both tolerances with $B=2048$. Lower is better. All results include search and deployment charges. The atomic reference pays for the visited probes and chooses its endpoint in hindsight with no scan or check fees. Matched doubling uses the new setup bill, horizon and check limit with the original doubling pattern, merging the suffix into the last permitted block. Exhaustive pays for complete program enumeration.

| Bits per work unit | Literal | Previous | Scheduled | Matched doubling | Atomic hindsight | Exhaustive |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 105.00 | 64.99 | 64.99 | 64.99 | 64.99 | 64.99 |
| 1/16 | 105.50 | 79.80 | 79.03 | 80.30 | 72.05 | 120.71 |
| 1/2 | 109.00 | 98.70 | 111.12 | 109.84 | 89.21 | 510.74 |
| 4 | 137.00 | 137.00 | 178.56 | 178.56 | 137.00 | 3629.53 |

At zero work price all 162 scheduled answers achieved the exhaustive minimum, consuming 2,028 planning units on average compared with 885 for enumeration. Prepayment is especially wasteful in this regime. At half a bit the schedule averaged 70.80 planning units including 13.91 for the two binary searches. A four-row input without forced rows planned blocks of 5, 5, 4, 4, 3, 3, 2, 2, 1, 1. Two forced rows shortened this to 4, 3, 3, 2, 2. The same count of forced rows can lead to different stopping times.

### Where the 55 losses occur

A perfect retrospective scheduler can merge all checks into one block ending at the desired probe, since the reserve makes the traversal independent of check times. [`merge_checks`](ScheduleEconomic.lean) gives the fee inequality. We evaluated every improving probe and immediate fallback. The rows in this table are alternative, nested cost assumptions on the **same 55 cases**. They are lower bounds on attainable losses once the specified setup is sunk.

| Hindsight comparison with literals | Better | Tied | Worse |
|---|---:|---:|---:|
| Free checks, no setup | 26 | 29 | 0 |
| One paid check when searching, no setup | 26 | 29 | 0 |
| After five scan units, one check if searching | 14 | 2 | 39 |
| After actual setup, one check if searching | 4 | 0 | 51 |

Thus 29 cases offered no strict gain anywhere along this traversal. Once the new setup was paid, changing checkpoint positions alone could rescue at most four original losses. In contrast, **46 of the 48 new losses** could have at least tied literals after the actual setup with better timing. This distinguishes the cost of acquiring information from the decision to keep going. The gap between a hindsight endpoint and a causal policy is still unresolved.

## Reproduction

Run from this directory with the pinned Lean toolchain and Python 3.10 or newer.

```sh
nohup bash verify_schedule.sh schedule_replay > schedule_replay.log 2>&1
```

The [checker](check_schedule.py) exhaustively scores all 65,535 partitions for horizons 1 through 16, across 136 horizon and checkpoint-limit pairs. It independently checks the larger optima from the capacity inequalities, replays the live choices from atomic improvements, and checks the previous 55 case identities against the committed prior grid. The [economic checker](check_economic.py) tests 1,296 small adaptive games over all nonincreasing integer paths. The experiment is deterministic with no fitting or random sampling. All rows sharing symbols or budgets are correlated. The results are finite comparisons within this grammar.

TSV loss fields are scaled by $q$. The `changes` column gives probe index, priced description bits including rent and deployment work. `planning` denotes just the binary search rounds, `paid` includes all planning work, and `tax` excludes the fixed setup. The comparison files are offline evidence. They are never read by the live Lean controller.

**Next discriminating test.** The goal is an economical adaptive scheduler. The work stops at an interval bound that ignores the earliest feasible depth of a useful program. The 29 cases with no profitable prefix and the 46 recoverable new losses point to separate issues. A cheap bound on the earliest profitable depth could veto wasted scans. Test that veto with every extra row inspection charged and the same failure identities before changing the grammar or traversal.
