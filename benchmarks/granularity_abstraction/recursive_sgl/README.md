# When does it pay to learn a graph language?

**Decision for this pilot.** Write the executable graph immediately. Learn a cheap order for trying programs, retain the elementary expansion and backtrack on counterexamples. Name reusable subgraphs for readability. Here the best search at equal field-work budget used the elementary language with a learned order. A second round of compression and a learned choice of language both fell short. A new kind of state did change what was attainable on a separate shortest-path task.

This is an intentionally small research implementation of the [graph programming proposal](../GRAPH_PROGRAM_SYNTHESIS.md), including its distinction between library learning, search and verification. See its citations for antecedents. [Mission and predictions](MISSION.md) and [frozen plan](plan/frozen.json) were saved at [28223031](https://github.com/jutaipal/self-abstracting-networks/commit/2822303162eebcd90b8c2482afdc6f277c743a32) before transfer scoring. The named `hasa-graphlang@92a5ab0d` revision could not be resolved on the remote. This uses the fallback IR from `finite-hasa-certificates@357766bc` and the [graph-rule learner](../../graph_rule_learner/). Nothing here depends on a particular private SGL syntax.

## What transferred?

Each row attempted the same **32 previously unseen program bodies** on four graph draws, giving 128 paired trials. The four measurements of a body are related. The second column uses the original 4,200 field operations per task. The last column is a secondary check with the cost of learning taken out of an equal total allowance of 537,600. Larger is better in the two solve columns.

| How the graph was found | Solved | Wrong accepted | Setup work | Setup + actual search work | Solved with shared ceiling |
|---|---:|---:|---:|---:|---:|
| Fixed atoms | 53 | 4 | 0 | 437,747 | 53 |
| Fixed, then rewrite | 53 | 4 | 8,383 | 446,130 | 53 |
| Direct with one learned call | 59 | 4 | 8,383 | 422,954 | 58 |
| Direct with nested calls | 42 | 6 | 8,383 | 412,566 | 42 |
| Remine from failures | 29 | 4 | 103,628 | 581,401 | 15 |
| **Atoms with learned ordering** | **65** | **4** | **8,383** | **411,495** | **63** |
| Nested calls + same ordering prior | 42 | 6 | 8,383 | 394,111 | 42 |
| Atoms replaying the nested order | 42 | 6 | 8,383 | 412,566 | 42 |
| Two decoy calls | 12 | 4 | 0 | 495,449 | 12 |
| Best constant on controller training tasks | 59 | 4 | 938,426 | 1,352,997 | Setup exceeds budget |
| H-ASA chooses language | 58 | 6 | 938,426 | 1,342,814 | Setup exceeds budget |
| Atoms, twice the search allowance | 67 | 4 | 0 | 666,342 | 53 |

[Original ranking](results/LEADERBOARD.tsv) · [Every attempt](results/held.tsv) · [Shared budget and error tails](results/shared_budget.tsv) · [CPU and memory](results/cpu.json)

- **What the representation changed.** Rewriting after discovery reduced 304 body operations to 136 written calls on the 53 solved trials, before storing arguments and definitions. This measures syntax only. Both orders of building and rewriting give executable graphs. Post-hoc here starts with an atomic symbolic program. Extraction from a trained neural net remains untested.
- **What the order changed.** The nested library and its atomic replay yielded identical expanded candidates, charged work, selected programs and errors task by task. A lossless change of syntax with the same expanded search list cannot improve this executor. Proof by induction on trials follows because the two executions see the same examples, remaining budget and rejection at each step. This leaves open faster implementations of the macro itself. A smoothed bigram order learned from the same solved examples did better than shortening calls. Comparing against atoms alone would have missed that.
- **Where recursion helped and hurt.** On four masked hops the second macro increased solves from 4 to 9 out of 32 relative to the first. On paths with gaps it reduced them from 24 to 2. The director chose one macro 76 times and nested macros 52 times. Its constant comparator used one macro throughout. That small difference in solves gives little reason to buy a controller here.
- **Where extra search helped.** On the held-out shapes every original arm solved 0/32, even with the doubled allowance. In a [post-hoc diagnostic](results/shift_probe.tsv) raising the allowance to 100,000 let all four tested schedules solve 31/32, each spending at most 48,116 per trial. On 9305324 a shorter rival passed training and failed confirmation. More budget cannot defeat that veto. These are the same tasks, so this diagnoses the stage of failure without providing fresh confirmation.

A solve requires absolute error below 1e-8 on **all 32** independent larger graphs. All other trials are either wrong acceptances or abstentions. Among 65 solves with the learned atomic order, 59 recovered the generating syntax and mode exactly. Four other accepted graphs failed, all on four-hop cases. Their predictions included nine errors above 2, maximum 6.03. The same four mistakes occurred with fixed atoms. On 9304108, `ncnb` passed for `ncnancnb`. Identical agreement on small graphs can hide an omitted middle. Each arm accepted 0/32 graph-label permutation controls. This is a low-power diagnostic, especially given abstentions. It cannot certify the error rate on structured alternatives.

## How to decide when to stop

Define setup work $F_l$, mean online work $c_l$ over **all** attempts including failures, and projected count $H$ of comparable new tasks. Expected total work in this model is $F_l+Hc_l$. Compare solve rate and severe errors first. If accuracy is adequate, an extra level with positive setup cost saves work exactly when

$$
H(c_l-c_{l+1}) > F_{l+1}-F_l.
$$

This comparison assumes a stable task mix and cold starts. With shared infrastructure use only additional setup. Count an attempted but unsuccessful learning stage if it has already run. For decisions on heterogeneous tasks assign value to a correct solution and penalties to wrong answers and catastrophic errors, all in the same units. Replace the per-task savings on the left by the **expected net gain** including those changes. Estimate on independent development tasks before committing the next level, and check on new tasks. The horizons below describe the measured mix retrospectively.

The one-call language saved 23,176 online units over 128 attempts against fixed atoms. At setup 8,383 that pays back after **47** similar tasks. The atomic prior saved 34,635 and pays back after **31**. The director spent more online than the prior, solved fewer and required much more setup. There is no break-even horizon against that prior at these rates. This does not give a universal depth limit.

### What these units buy

One application of an elementary field operation to a graph costs one, including each union and two operations for the weighted readout. Count actual iterations and early rejection. The C executor expands macros completely. Source, repair and meta training include scoring their solutions. Diagnostics cost a nominal 128 units per mission. Transfer evaluation, synthetic data generation and null audits are outside the solving budget. The shared-ceiling check divides the remainder equally, rounds down and does not reassign unused work. [checks.py](checks.py) reran all 1,280 feasible attempts and checked the acceptance prefix exactly.

These are algorithmic charges. They miss dictionary construction, sorting, variable graph density and some Python overhead. [Process CPU times](results/cpu.json) separately include menu construction, fitting, packing observations and solving, excluding imports, C compilation, dataset generation and final external scoring. The two mining passes took about 0.15 and 0.09 ms, respectively. Including setup the fixed, one-call, prior and director runs used about 0.167, 0.250, 0.270 and 0.726 CPU seconds. The doubled baseline used about 0.169 s. The cheap C loop makes extra enumeration competitive. **There is no demonstrated CPU speedup from learning.** Peak process RSS was 48,856 KiB across arms. These are single runs. For both controller comparators we conservatively charged the same meta experiment, including the small fit cost in CPU time. Timing files vary across runs.

## The executable language and its learner

[terrain.py](terrain.py) owns the latent programs, graph draws and edge-set reference interpreter. [sgl.py](sgl.py) owns synthesis, the reversible compiler and the nested SAN graph. [scan.c](scan.c) runs proposed bodies on bitsets. The seed starts a Boolean node field. `n` replaces it by all neighbours. `a`, `b` and `c` intersect with a state. Union with the incoming field occurs after the whole body. Run once or to stability, multiply by the supplied signed weights and sum. This readout, the mode alternatives and the permitted types are supplied. There are 893 words of at most eight atoms and 1,786 programs. No code for the target is passed to search.

The solver orders by shortest call count, expanded size and lexical order. Backtracking here means rejecting a provisional complete program after a counterexample and resuming enumeration. Three training graphs give a provisional fit and thirteen more can undo it. A held-out block of twelve can veto only once. The solver never adapts to that veto or to final scores. A shortest parse keeps the expansion of every learned call. The same program can always be reopened, edited and rendered with any other library. This is bounded enumeration with rollback, without gradient training or local DAG surgery.

[pilot.py](pilot.py) runs three levels of learning.

1. Solve 12 short source problems on observations with fixed atoms. Abstract state literals as arguments, count adjacent token pairs in the solutions and add the most frequent repeated pair. Run the same operation on the new parses. This produced `M0(c) = n then mask(c)` and `M1(c,d) = M0(c) then M0(d)` in execution order. For example `01:bca` executes `nbncna`. The separate atomic prior adds 0.18 times the Laplace-smoothed bigram surprisal in bits to the call count.
2. On 12 separate repair bodies, compare nested and elementary searches. Mine a replacement from the three successful elementary programs with higher utility. The resulting `nn` helped gaps but cost many triple-hop solves. Recovery by changing the library can itself overfit.
3. On 30 further bodies in both modes, run all four actions and give the [pinned H-ASA director](https://github.com/jutaipal/self-abstracting-networks/blob/6f0118bfa752ffbda6957c86f52aaa635c2d7545/san/hasa/director.py) gains relative to atoms. Utility is solved minus half the fraction of available search work spent. It sees only residual energy after seed subtraction, fraction consistent with seed only, and maximal colour-weight alignment from training observations. The unused hint column is zero. After two critic rounds freeze its symbolic rule. The director can retain atoms, adopt either learned level or switch to the repair. It cannot invent state types. See [training records](plan/learning.json).

The manifest seed is 90623. No expanded body is shared across source, repair, meta, transfer or the three-hop diagnostic. This checks syntactic leakage. Subexpressions deliberately recur, and distinct words can be equivalent on finite data. The 32 transfer bodies use seeds 93041, 93043, 93047 and 93053, alternating modes. Each trial fits on 16-node random trees with extra edges, then faces 34-node preferential-attachment graphs with a spanning cycle. Inputs include discrete states, a distinguished seed and independent normal weights. Phase-specific random streams separate graphs. Null controls permute whole labels within each split on eight trials per seed. [Checks](results/checks.json) compare all 1,786 programs on three independently drawn graphs against both the set reference and SAN IR. Evaluating the first graph separately checks for interference from other batch members. All accepted transfer outputs were checked against the SAN evaluator too.

## Two different reasons to enlarge the search

These are targeted diagnostics on [G11 and G12](../granularity_tasks.py) at seed 97631, with knowledge of earlier failures. They are separate from the transfer score. [Outcomes](results/challenges.tsv) · [All queries, labels and predictions](results/challenge_predictions.json) · [Code](challenges.py)

### Missing information on the three-hop bridge

All 360 in-distribution examples, including the 90 in-distribution test graphs, agree for one pass and full repetition. Consequently no deterministic selection using just those observations can be correct in both worlds. The original generator deliberately retains only shifted examples with a difference above 0.25. Choosing the shorter rival made 180/180 errors there, RMSE 1.181, including 14 above 2.

The solver fits `nbncna` and constructs a path with its state sequence twice. Only vertex six, counting from zero, has unit weight. Seven more vertices of state zero and weight zero extend the path to **14 vertices**, within the specified 14–24 range. The two answers are 0 and 1. A positive observation rejects the one-pass program and is included on the next attempt. Under repetition the new answer passed all 180 shifted cases. Under the counterfactual one-pass labels, using the same input graphs, all 180 passed too. Each arm used at most one label, reported separately from field work, under a diagnostic cap of 18,000. Atoms worked as well. One query here distinguishes this pair of hypotheses only.

The [first diagnostic](https://github.com/jutaipal/self-abstracting-networks/commit/5c4fe78610052f691715d9b071edd8f49621678c) used the mathematical seven-node witness outside the query domain. Discard it as benchmark evidence. [d8616d6b](https://github.com/jutaipal/self-abstracting-networks/commit/d8616d6b515090fa01e24b988f812d0b3385caab) enforces the domain and records the valid rerun. Its scores and work counts matched.

### Missing memory on shortest-path parity

A triangle breaks the shortcut of asking whether an even walk exists. The one-register search exhausted all 1,786 candidates without fitting the data. This only rules out that finite list. I supplied the [two-register machine](registers.c), two sequential accumulating writes per round, either source and destination, and up to three instructions per write from neighbour, state-1 restriction and exclusion of either register. This changes both memory and available operations. The search chose the wiring and instructions from $[4(1+4+16+64)]^2=115{,}600$ alternatives. No parity or shortest-path subroutine is called.

Neither schedule succeeded at 4,200 or 30,000. With a five-million ceiling, atoms found a solution after 18,607 candidates and 230,388 work units. Counting the mined masked hop as one call for ordering found the same program after 6,579 candidates and 81,472 units, before library setup. [Timings](results/register_cpu_ns.json) include compilation of the candidate lists separately. The two-register log uses −1 for unmeasured call and rollback counters. No candidate matched shuffled training labels in a full scan.

Let $N$ return open neighbours restricted to allowed vertices. For an allowed seed $s$, the fitted instructions `0→1:na` and `1→0:nay` are precisely

$$
X_0=\{s\},\quad Y_0=\varnothing,\qquad
Y_{k+1}=Y_k\cup N(X_k),\qquad
X_{k+1}=X_k\cup (N(Y_{k+1})\setminus Y_{k+1}).
$$

**Why this works.** After round $k$, $X_k$ is exactly the vertices at even shortest distance at most $2k$. The auxiliary $Y_k$ contains every odd-distance vertex through $2k-1$ and nothing farther than $2k-1$. It may contain even-distance vertices. Both statements hold initially. Every newly required odd vertex at distance $2k+1$ has a predecessor in $X_k$, so the first update supplies it and cannot reach farther. Every vertex at distance $2k+2$ has a predecessor in the updated $Y$ and lies outside that $Y$. The second update therefore adds it. No odd vertex can enter because all reachable odd distances within this bound are already covered by the updated $Y$. This proves the induction. Both stored sets only grow, so at most $2|V|+1$ sweeps including a final equality check suffice. This argument uses the execution order and holds even on odd cycles. Exclusion need not be monotone in its second argument. This is a hand proof.

There were zero errors on the 180 shifted graphs. The [exhaustive small audit](results/audit.json) covered all 1,024 simple undirected labelled five-node graphs and 16 admissible state masks with seed zero allowed. Powers of two encode the output set uniquely. C, SAN IR and the independent distance oracle agreed on all 16,384 cases.

## Open problem for the next experiment

- **Goal.** Learn when to request a discriminating input, keep searching or introduce a new field.
- **Where I stopped.** The controller selects among fixed library edits. I provided the two-register option and query construction as separate interventions. The controller did not discover those options.
- **Clues.** The shifted family recovered with more computation. The two bridge worlds gave exactly the same observations. Even exhaustive search failed in the original parity grammar.
- **Likely unlock.** Give the director evidence about remaining rival disagreements, search coverage and failure with different amounts of memory. Keep the elementary language as a reversible fallback.
- **Smallest discriminating experiment.** Mix unseen problems of those three types under opaque identifiers. Charge for queries, training and unsuccessful searches. Compare choosing a remedy with spending the same budget on enumeration and with the best fixed remedy. Require improvement on a new set of draws. Preserve the split and independent evaluator. Replace the path-only grammar if additional memory improves held-out reliability after cost.

The eight-operation bound, exact labels and 63-vertex bitsets are pilot limits. No conclusions here about noisy observations, rare biological mechanisms, unrestricted graph programs, neural residuals, PWM500, GAME, GPU performance or formal verification in Lean. The adjacent [earlier wall report](../OPEN_WALLS.md) and [mission](MISSION.md) retain the wider objectives.

## Replay

Use a clean checkout of this research branch containing the parent benchmark modules and a Git object for the pinned director commit. Tested on Linux with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and GCC 14.2.0.

```sh
cd benchmarks/granularity_abstraction/recursive_sgl
nohup bash replay.sh > replay.log 2>&1
```

If the director commit is absent locally, set `SAN_RC` to an absolute directory containing only `san/hasa/director.py` and `san/guards/kraft.py` from `6f0118bfa752ffbda6957c86f52aaa635c2d7545` with that directory structure. [context.py](context.py) checks both hashes. The run here used that minimal copy. [replay.sh](replay.sh) prints the output directory, rebuilds both executors and compares ten deterministic outputs byte for byte. The corrected rerun passed. CPU and RSS observations are kept separately from the deterministic checks.
