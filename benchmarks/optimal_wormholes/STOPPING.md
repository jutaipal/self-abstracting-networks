# When does further abstraction pay for the search?

**Continue when the expected saving from the best affordable continuation exceeds its additional search and deployment cost.** Ties stop. An expensive first step can still be worthwhile if it opens a sufficiently valuable later choice. A fixed budget and error tolerance by themselves determine feasibility. Valuing unused work requires a price or another use for it.

[Protocol](STOPPING_PROTOCOL.md) · [Decision theorems](StopDecision.lean) · [Certificate](StopProof.lean) · [Observed runs](stopping_results/grid.tsv) · [Held-out comparisons](stopping_results/heldout.tsv) · [Verification](stopping_results/verification.txt)

## Two answers with different guarantees

* **One new dataset, no previous traces.** Maintain a feasible incumbent, derive bounds from the rows already assigned, and discard hopeless subtrees. The search may finish with a proof that further paid search cannot improve the result. A forced budget stop has a weaker guarantee. With zero price and sufficient remaining deployment slack, a certificate gives the global MDL optimum in the [nested language](NESTED.md).
* **Experience from previous searches.** Learn when to stop earlier from the hit and miss sequences of comparable jobs. The Bellman policy minimises average paid cost on the empirical distribution over those traces. At test time it sees only its own progress and the resource limits. It may stop too early or spend too much on an individual job.

### What is priced?

Let $L(s)$ include deployed bits and rent per retained definition, $D(s)$ include reconstruction, construction and installation, and $C$ be planning already spent. With $q>0$ and $p\ge0$ minimise

$$
J=qL(s)+p(C+D(s)),\qquad C+D(s)\le B.
$$

The earlier storage cap and pointwise error limit $e$ still apply. The ratio $p/q$ expresses the opportunity cost of a unit of work in bits. Zero recovers the original constrained MDL objective. For a challenger $t$ requiring $h$ more work, [`worth_iff`](StopProof.lean) gives the exact break-even condition

$$
qL(t)+p(D(t)+h)<qL(s)+pD(s).
$$

Past work cancels in this decision and remains in the final bill. One cannot know the future saving simply by substituting a result found after an exhaustive run. [`ambiguous`](StopPolicy.lean) gives two indistinguishable current observations, both costing 100. A five-unit probe leads to 65 in one and 105 in the other. No decision based only on that common observation is optimal in both.

### A certificate from the current data

[`lower`](StopBounds.lean) proves that a partial program's label tape is a prefix of every descendant tape. Future occurrences can only narrow the set of allowable curves. For each index and coordinate the least feasible nonnegative value is the maximum observed offset minus $e$, floored at zero. If it violates any upper error limit, every descendant fails. The minimum payload price, stored dictionary, deployment work and already committed code are lower bounds. In particular a merge can move its children's wires into a definition, but still has to encode them once. This argument uses the specific append-only grammar. It need not hold for arbitrary rewrites of an earlier layer.

[`search`](StopProof.lean) starts with literal rows and explores the original constructors in reverse depth-first order. Reading costs one unit per row. Each visited state costs two units, one ordinary probe and one extra for checking bounds and control, plus any configured probe surcharge. A probe includes fitting, expansion, the incumbent update and any checkpoint decision. A full scan pays one unit per state with default settings. The units count abstract operations. Wall time depends on the implementation. Frontier RAM is outside the deployed dictionary limit.

Before a probe we reserve enough to deploy the current winner. After paying for a prefix we only open its children if a feasible descendant could strictly improve on the incumbent even after paying for **at least one further probe**. [`survives` and `visit_safe`](StopProof.lean) show that any affordable improving challenger is still covered by the frontier. The output labels have precise meanings.

| Status | Meaning |
|---|---|
| `proved` | Empty frontier. No new model reachable with at least one more paid probe can repay the added work from this point. Earlier stopping could have been cheaper. |
| `reserve` | A further probe could compromise the incumbent's deployment. No claim of optimality. |
| `policy` | An empirical decision stopped a funded search with unresolved branches. |
| `short` | Even reading and emitting all rows is unaffordable. |

[`exact_mdl`](StopProof.lean) gives a sufficient global certificate at zero price when the remaining budget covers one tick and every possible deployment. [`online`](StopDecision.lean) proves the budget, capacity and decoded error bounds for **any** policy on a funded job. A suboptimal stopping policy still preserves those guarantees.

### Deriving the policy

The checkpoints are at 0, 1, 2, 4, 8, …, 1,024 visited states on the grid. A hit means the incumbent improved in $qL+pD$ since the last checkpoint. No future losses enter that bit. Exhausted searches stay at their final loss. On historical traces with a common observed history $H$, let $S(H)$ be the sum of current losses including all work paid. Then

$$
V(H)=\min\{S(H), V(H0)+V(H1)\}.
$$

At the last checkpoint $V=S$. Empty groups contribute zero. Continue only if the sum for the two successor groups is strictly smaller. The child costs include the next tranche, including trials that buy nothing. Summing, instead of averaging the two child means, preserves empirical branch frequencies. The policy class sees only the hit history within each fixed price, budget and error setting. No feature identifies the job. The procedure does not learn the grammar, the traversal or the price.

[`bellman`](StopPolicy.lean) proves the recursion, [`actual`](StopReplay.lean) links replay to a fresh live execution, and [`live_optimum` and `buy_next`](StopDecision.lean) prove the overall decision criterion. A current policy may be used on a previously unseen job. The empirical optimality statement concerns the fitting sample. The hard resource and error bounds apply to the new job.

## Results

**Five-row example.** The 86-bit nested program required 273 visited states for certification, hence $5+2\times273=551$ planning units and 10 deployment units. Exhaustive nested search used 7,791 planning units and the same deployment. At $B=7{,}796$ it could afford only 171 bits of literal output, while the bounded search still achieved 86 bits. At $B=100$ the bounded search returned 89 bits without a certificate. Reordering identical rows gave 87 bits, the flat optimum for the original order. [Examples](stopping_results/examples.tsv) and [comparisons](stopping_results/comparisons.tsv) include the failed and boundary cases.

**Why stop earlier?** At a half bit per work unit on the original five rows the literal program costs 176 equivalent bits. After 16 probes the incumbent has 95 bits and total paid cost 119 equivalent bits (37 planning units and 11 deployment units). At certification, 86 bits have cost 355.5 equivalent bits. Paying for certainty lost more than the final nine bits saved. The comparison at 16 probes uses hindsight.

**Held-out grid.** The earlier 81 four-row words were crossed with two tolerances, four budgets and four prices. Each of 15 folds excludes every ordering of one multiset of centred rows. Training and test share the three-symbol alphabet. Each setting is fitted separately. The 2,592 jobs form a complete finite grid with correlated permutations. No random seeds or sampling were used.

Mean total loss in equivalent bits at $B=2{,}048$ across all 162 word and error pairs per price follows. Lower is better. Fixed chooses the best common checkpoint on the same training folds. Hindsight sees each test trajectory and is unavailable online. Full continues the bounded search until certified or forced to stop. Exhaustive pays for all 881 states plus the four input rows, then deploys the cheapest affordable priced model.

| Work price | Literal | Fixed | Learned | Full | Exhaustive | Hindsight |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 105.00 | 64.99 | 65.12 | 64.99 | 64.99 | 64.99 |
| 1/16 | 105.50 | 73.40 | 73.18 | 87.37 | 120.71 | 72.96 |
| 1/2 | 109.00 | 96.31 | 92.90 | 222.75 | 510.74 | 90.69 |
| 4 | 137.00 | 137.00 | 137.00 | 760.81 | 3629.53 | 137.00 |

At zero price the full search matched all 162 exhaustive optima using 351.67 planning units on average, compared with 885. The learned rule missed six optima, all at zero tolerance. At half a bit the learned policy spent 27.01 planning units on average. It beat the fitted fixed depth on 28 jobs, tied on 132 and lost on two. It also lost to the literal baseline on 47 jobs, all at zero tolerance. At price four it bought no probes. A smaller training loss is no guarantee of individual benefit.

The live budget covers reading, probing, control and deployment on the current job. Previous traces and policy fitting are offline. Generating one historical trace for each distinct grid job would require 326,376 read and probe units across the entire experiment, before the CPU cost of fitting. The policy comparisons assume reusable traces. A one-off job without history should use the direct bounds or budget for collecting evidence. The empirical policy has no demonstrated net savings after cold-start training.

## Reproduce

Use [the pinned Lean version](lean-toolchain), its C compiler and Python 3.10 or newer. From this directory run

```sh
nohup bash verify_stopping.sh stopping_replay > stopping_replay.log 2>&1
```

The script builds from source, audits all 38 new theorem dependencies, runs every deployment twice and checks byte identity, then runs [the independent checker](check_stopping.py). It uses the earlier [enumerator](check_nested.py) to enumerate all construction histories and feasible numerical bodies within a justified finite box. Blank exhaustive costs mean the full scan and deployment cannot both fit. The raw costs in TSV files are in integer units of $1/q$ bits. Signed trace entries are checkpoint losses with `+` for a hit and `-` for a miss. For `learn` rows the trace column gives fold identifier, total training loss, seven-tranche training optimum and the policy. Policy encodings use prefix order with `s` for stop and `g` followed by miss and hit subtrees.

The [policy table](stopping_results/policies.tsv) records each fold’s training size, attainable cost count, optimum, historical probe and read cost, and fitted policy. The independent checker explicitly enumerates 43,200 small stopping trees across 480 fits through seven tranches. At all 11 tranches it constructs the complete set of attainable training costs using bit-set sums of child costs and union with stopping. This covers 11,221,353,057,384 trees across fits with empty histories collapsed, without executing each tree separately. It checks the minimum against Lean and checks each held-out execution separately.

**Follow-up.** [Single-problem stopping](SINGLE.md) addresses the question below with a paid data scan and a minimax regret criterion.

**Original open problem.** The goal is to decide whether to search on a single unfamiliar job without an existing trace library. The unresolved interval lies between a loose optimistic bound and the unknown next useful program. The zero-price misses and the costly five-row certificate show both failure directions. A stronger bound on the suffix or a richer observable progress statistic could narrow the interval. The smallest discriminating test is to charge for that statistic and repeat these held-out folds, including the 47 literal losses, before enlarging the grammar.
