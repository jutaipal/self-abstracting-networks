# Optimal wormholes under a compute budget

**A useful intermediate representation can be worth building, using and then discarding.** This Lean 4 development separates the best path to a model, the size of the deployed model and the value of retaining a new primitive. It gives an exact search theorem, a constructive example that derives the primitive from the observations, and a counterexample to any universal choice from data, budget and error alone.

[Protocol](PROTOCOL.md) · [General paths](OptimalWormhole.lean) · [Synthesis](Synthesis.lean) · [Timing and deployment](Deployment.lean) · [Necessity](Counterfactual.lean) · [Examples](Examples.lean) · [Price limit](PriceLimit.lean) · [Verification](results/verification.txt)

## [When is lossy removal safe under shift?](SAFE_REMOVAL.md)

For a fixed compute budget and a limit on how much each training block can be upweighted, the worst error is attained by concentrating on the hardest blocks. Four fresh time series show why the assumption matters. A paired check stopped two harmful removals and allowed two beneficial ones across three seeds, with five abstentions. Future changes in loss exceeded the paired bound for 9 of 44 candidate removals. [Lean proof](SafeRemoval.lean) · [Protocol](SHIFT_PROTOCOL.md) · [Held-out scores](shift_results/cases.tsv)

## [Which primitives to load and retain](DISCOVERY.md)

Calibrate a three-fit policy on early observations from six Beijing sites. Test on six different stations in later years. The primary lossy rule reduced code size but failed the error criterion after confirmation in all twelve jobs. Exact compilation preserved four successes. [Frozen protocol](LOAD_PROTOCOL.md) · [Scores](load_results/evaluation.tsv) · [Limits under shift](TransferBarrier.lean)

## [Joint removal versus multiple axiom sets](PAIRED.md)

Eight fits per method. The reduced hourly programs ran with 15 of 29 optional family references. Refitting on those inputs alone recovered none of the nine original prediction vectors. No hourly upgrade passed the gate. Daily search matched the minimum feasible family count 9/9, usually with raw inputs alone. [Lean coverage criterion](ArchiveCover.lean) · [Decisions](paired_results/picks.tsv)

## [Wave 0 on a real instrument and a reversible primitive sieve](SIEVE.md)

One site supplied 357 complete days. A six-fit SC search reproduced all nine initial exhaustive screening choices. Future performance depended strongly on calibration date. The full topology option earned 10 bits across 24 additional jobs before compute costs. Sharing the geometry mattered. [Lean price rule](PeelingPrice.lean) · [Pre-search value](SieveOption.lean) · [Real-instrument results](sieve_results/)

## [Which Layer 1 features belong in Wave 0?](LAYER1.md)

Keep the original evidence and offer inexpensive group radii, local peaks and Fourier features to SC. On fresh synthetic sources, block RMSE fell from 0.740 to 0.518 with separate confirmation against the incumbent. Removing all dormant coordinates lost independent signals. On the earlier pilot, all 72 rounded blocks stayed identical. The decoded ground-truth check found 19 errors above one when calibration and compression each consumed an error allowance.

## [Can the first pass pay for the decision?](REUSE.md)

Keeping aligned residual intervals recovers the five missed cases and retains 161 strict wins at unchanged or lower mean cost under the original tariff. The streamlined direct baseline remains cheaper on the two small sets. On whole synthetic Wave 0 blocks, fitting Semantic Composer after anchor calibration exposes 36 shared representations. Re-pairing intact channels erases every gain with the marginal data fixed.

## [When does deeper search pay?](DEEP.md)

The [paid controller](DeepGate.lean) recovered all five missed continuations and retained all 161 strict wins against literals. The [cost of deciding](DeepEconomics.lean) exceeded the potential savings on the original three-row set. A separate set with more shared structure saved 16 bits across 192 jobs after charging all refusals. [Results by input](deep_results/paired.tsv)

## [Should the search start?](ENTRY.md)

The paid decision pass builds a legal fallback from the observations. At half a bit per unit it improved all 105 previous wins, turned both ties into wins and recovered 54 of 55 losses. [Lean proves why one loss remains](EntryBarrier.lean) if inspection has a positive marginal cost. [Paired tests](entry_results/paired.tsv) distinguish the value of the fit from the cost of further search.

## [Choosing block sizes and checkpoints](SCHEDULE.md)

The [integer scheduler](Checkpoint.lean) minimises the worst delay in noticing a useful stopping point. With all planning costs charged, the half-bit test kept all 55 prior losses and introduced 48 more. The [economic theorem](ScheduleEconomic.lean) explains why unrestricted worst-case regret favours immediate output in this setting. [Per-input diagnosis](schedule_results/diagnosis.tsv) separates timing from setup costs.

## [When to stop on a single problem](SINGLE.md)

The [one-problem controller](SingleController.lean) needs no prior search traces. It prices the work of learning a lower bound on this input, then balances the risk of stopping too soon against the risk of wasted probes. [Tests against exhaustive search](single_results/verification.txt) include failures on tight budgets.

## [When further abstraction pays for its search](STOPPING.md)

A data-dependent lower bound certifies when another probe cannot repay its cost. A second rule learns when to stop earlier from historical search traces. On the five-row example, certification took 551 planning units compared with 7,791 for exhaustive search. [Held-out results](stopping_results/heldout.tsv) include the cases in which stopping early lost compression.

## [Extension to multiple nested representations](NESTED.md)

The [nested optimiser](NestedOptimal.lean) derives which curves to build, which ordered blocks to combine and how many definitions to keep. It returns **all optimal build and retention counts**. In the five-row example it constructs three definitions and keeps two. The gain over the best flat dictionary is one bit. [Budget and storage tests](nested_results/examples.tsv) show when that gain disappears.

The sections below describe the original single-body result and general path theory.

## What is optimal?

The objective here is minimum **final description length** subject to budget $B$ and pointwise error $e$. Alternatively, the same generic solver can minimise the **largest temporary increase** in description length needed to reach a specified goal. The distinction is operational. One optimal route may be expensive to enter, and a cheaper route may leave a larger model.

For a path $p$ starting at $s$, write $W(p)$ for the sum of its action costs, $C$ for reserved planning work, $L$ for state size, $T(p)$ for its endpoint and $H$ for a temporary size ceiling. The feasible set consists of legal paths satisfying

$$
C+W(p)\le B,\qquad T(p)\text{ deployable},\qquad
E(T(p))\le e,\qquad \max_{v\in p}L(v)\le H.
$$

The initial state counts towards the peak. The empty path is included. Temporary working states may fail the final error condition. An application that must predict at each intermediate step can restrict the allowed edges accordingly.

In [OptimalWormhole.lean](OptimalWormhole.lean), `System.next` gives the permitted one-step constructions. States may carry data, a partially constructed program, scratch objects and a dictionary. Each state has finitely many outgoing edits. Each edit costs at least one work unit, so all affordable paths, including those with cycles, have length at most $B-C$ when planning is affordable. The search enumerates this finite tree, checks actual costs, and minimises a supplied natural-valued score. It needs no global catalogue of complete states.

| Lean result | Meaning |
|---|---|
| `paths_iff`, `candidates_iff` | Every feasible path is covered, and every returned candidate satisfies the constraints. |
| `optimal`, `infeasible_iff` | A returned path minimises the score over all feasible paths. An empty answer certifies absence under those constraints. |
| `minimax_iff` | For a successful minimum-barrier run, a target is reachable under a new height cap exactly when that cap covers the returned barrier. |
| `required_iff` | An intervention occurs in every optimum exactly when forbidding it makes the problem infeasible or strictly increases the best score. |
| `indistinguishable`, `no_future_oracle` | A policy observing identical data cannot guarantee two incompatible future-optimal decisions. |

This extends the repository's [fixed shortcut and reachability results](https://github.com/jutaipal/self-abstracting-networks/blob/e890128019585d93a205693daab7df5136b39369/adversarial_self_abstractor/particular/music_demo/proofs/WormholeTheory.lean) and [temporary bridge result](https://github.com/jutaipal/self-abstracting-networks/blob/e1d3d0d12f6be0ea04dd4d3a95dda67dd1198934/inference_self_abstraction/proofs/WormholeFluidAndRoleTheory.lean). The new definitions stand alone. The proof does not import or assume those earlier theorems.

In the [six-state example](Examples.lean), four work units permit a 60-bit final state by climbing 25 bits, while a zero-height path reaches 75 bits. A subsequent compile step can bring the latter down to 68. Minimum peak and minimum final size choose different paths. Ties use enumeration order. The graph example has zero reserved planning cost to isolate the path question.

## Construct the representation from observations

The concrete solver has a stronger guarantee for one specified language. It receives $n$ rows of width $w$, with first values $a_i$. Choose any subset $S$ of rows for a shared residual curve. Literal rows are exact. A selected row predicts $a_i+f_j$ at column $j$, for an arbitrary nonnegative integer curve $f$. The data supply the curve. No list of curves is provided.

For fixed $S$ and tolerance $e$, the least possible curve is

$$
f^*_j=\max\left(\{0\}\cup\{y_{ij}-a_i-e:i\in S\}\right).
$$

Every admissible curve must reach this lower bound. If $a_i+f^*_j>y_{ij}+e$ anywhere in $S$, no curve can work for that subset. Otherwise this curve works and is componentwise minimal. Its unary length and construction cost are therefore minimal. `synthesis_iff` and `reduce_body` allow the optimiser to eliminate the entire unbounded curve search. `joint_optimal` proves a global optimum over every mask, every admissible curve and both deployment choices in this language. `pointwise` checks the resulting error bound separately at each coordinate, including exceptions.

**When to build and use it.** A mask marks the actual uses. `just_in_time` proves that materialising immediately before the first marked task and releasing temporary scratch after the last minimises the uninterrupted live interval for that mask. The mask itself is optimised jointly with the curve. This assumes the full batch is already available and construction can occur at the boundary. No future examples are predicted by this timing theorem.

**Whether to keep it.** If $k>0$ rows use a body of $s$ bits, storing independent expanded copies costs $ks$. Storing one shared definition costs $s+r+kp$, with storage overhead $r$ and per-reference cost $p$. For the same feasible uses and body, retention strictly wins exactly when

$$
(k-1)s>r+kp.
$$

This is a local comparison. [`compulsory_iff`](Counterfactual.lean) handles the global question by allowing every other choice to change when storage or a specific use is forbidden. A zero gap means an equally good solution can omit it. Ablation is a separate diagnostic solve and must be charged separately if requested during operation.

## A worked example

The [example](Examples.lean) sees the following rows in order, indexed from zero.

| Row | Values | Decision at $B=57,\ e=1$ |
|---|---|---|
| 0 | 80, 1, 90, 2 | Preserve as a literal exception |
| 1 | 10, 13, 10, 15 | Build and use the shared curve |
| 2 | 40, 41, 42, 43 | Use it again |
| 3 | 60, 63, 60, 63 | Use it and keep the shared definition |

It derives **[0, 2, 1, 4]**. None of the original rows has this shape after subtracting its first value. For instance, row 2 becomes [40, 42, 41, 44], with maximum absolute error one. At $e=0$ the same shared approximation is rejected.

| Budget | Error bound | Chosen rows | Deployment | Final bits |
|---:|---:|---|---|---:|
| 8 | 1 | None | Bypass search and emit literals | 133 |
| 40 | 1 | None | Literals after search | 133 |
| 48 | 1 | 2 | Temporary curve [0, 0, 1, 2] | 116 |
| 52 | 1 | 1, 2, 3 | Compile separate copies | 94 |
| 57 | 1 | 1, 2, 3 | Retain one definition | 84 |
| 57 | 0 | 3 | Compile one exact copy | 119 |

The 84-bit result includes 5 flag and mask bits, 32 literal bits, 24 anchor bits, 11 curve bits, 6 storage bits and three 2-bit pointers. Lean proves the optimum and a 94-bit lower bound when retention is forbidden. Forbidding row 0, 1, 2 or 3 individually gives respective optima of 84, 103, 105 or 106 bits. These marginal effects are conditional and need not add up.

**Data, $B$ and $e$ alone are insufficient.** At storage charge 6 every optimum retains the body. At 16 there is a tie. At 30 every optimum discards it. [`price_blind_impossible`](PriceLimit.lean) proves that even if the other decisions can adapt to the storage price, no price-blind retention policy works in both settings. There is a separate obstruction for unknown future reuse. The decision here is for the supplied batch.

## Cost model and limits

- The concrete size interpretation requires rectangular byte-valued observations. One mode flag and $n$ mask bits are always charged. Raw cells and selected anchors cost eight bits each. Each residual entry costs $1+f_j$ bits. Rows using local copies are independent compiled outputs. A decoder allowed to reference one implicit global body for free would change the comparison. Lean proves the stated integer objective. The generic functions also accept arbitrary natural lists, using zero for missing coordinates and ignoring columns beyond the declared width. Validate the data contract before interpreting these prices as byte codes.
- Compute is abstract work. The full planner reserves `readCost` plus $2^{n+1}$ times the declared cost of scoring one mask and mode. `exact_meter` proves the count including rejected schedules. A probe covers the full candidate assessment. Price it for the machine and row width of interest. The generic graph solver takes a supplied planning reserve and proves a path-work bound. Neither solver measures or certifies hardware instructions or wall time.
- In the example, 4 read units and 32 schedule probes leave 21 of 57 units. One unit per output row, one setup unit, 11 body-construction units and 5 installation units use exactly those 21 units. Inlining eliminates installation. The bit optimality result is conditional on these prices. Searching is exponential in row count, even after eliminating the curve variables.
- `run` distinguishes full optimisation, direct fallback, inability to launch either route, and an unsuccessful paid search. `direct_safe` always guarantees an affordable fallback. `direct_only` proves that no paid plan could fit when each use costs at least as much work as emitting a literal and the reserve fails. For cheaper per-use execution the fallback is conservative and can miss an affordable alternative. No universal optimality among different planning algorithms is asserted.
- The error bound is on supplied coordinates, with no distributional or future guarantee. The language assumes translation by the first value, one nonnegative curve, selected exceptions and two storage modes. The path theorem accommodates richer edit generators. It does not infer a universal language or an unrestricted optimal axiom system.

## Verification and reuse

Run in this directory with Lean 4.16.0 and Python 3. No mathlib or other packages are needed.

```bash
nohup bash verify.sh replay > replay.log 2>&1
```

The [verification script](verify.sh) builds in a clean temporary directory with warnings fatal. The [audit](results/axioms.txt) covers 59 theorem declarations including support lemmas and examples. The [independent enumerator](check_grid.py) matched every returned mask, curve, storage choice, work and price on [4,374 cases](results/grid.csv), covering all 729 ternary three-row, two-column tables, two error limits and three cost regimes. It enumerates every curve with entries 0 through 2. Clipping a larger entry to 2 cannot increase the error on this grid or cost more. This finite cross-check has no random seeds. [Raw output](results/verification.txt) also covers empty input, zero budget, a reordered batch, a failed search and an outlier.

To use the concrete solver in Lean, import `Deployment` and call `Wormhole.Synthesis.run` on a `Job`. For a chosen schedule `z`, the template is `body d z`, the use positions are `times z.use` and storage is `z.keep`. See [Examples.lean](Examples.lean) for executable calls. For a different grammar implement `System.next`, `bits`, `error` and `terminal`, then call `solve` with an explicit score and limits.

**Original follow-up goal** — extend optimal construction to multiple nested, learned primitives. See [the extension](NESTED.md) for the completed finite search and remaining scalability question. **Where I stopped** — the concrete theorem covers one reusable body and a complete batch. **Clue** — the componentwise lower envelope removes an unbounded search when costs grow monotonically. **Likely unlock** — a proved dominance rule for partial dictionaries that preserves shared costs and future opportunities. **Smallest discriminating experiment** — on two interleaved families compare that rule with exact two-body search, a one-body solver and an aliasing control under equal metered budgets. No biological or application-level performance claim is made.

1 January 2027. Conceptual question from J. Taipale. Lean implementation and testing by OpenAI Codex, GPT-6.
