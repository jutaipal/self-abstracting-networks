# When does deeper search pay?

**The controller recovered all five missed opportunities and preserved all 161 strict wins over literals.** The five accepted blocks saved 14.5 equivalent bits after decision costs. The 187 other decisions on the same set cost 223.5 bits. The resulting **209-bit net loss** makes the prior stopping rule cheaper on average on this set.

[Protocol](DEEP_PROTOCOL.md) · [Paid controller](DeepGate.lean) · [Recovery and retention proofs](DeepProof.lean) · [Value of the decision](DeepEconomics.lean) · [Paired results](deep_results/paired.tsv) · [Verification](deep_results/verification.txt)

## Two different comparisons

The [previous conservative controller](ENTRY.md) already paid to fit each row separately. Keep that answer as the incumbent. Work costs half a bit per unit, the budget is 2,048 and the original nested grammar, error bounds, probe order and block sizes are unchanged. A recovery requires a strictly cheaper answer than the incumbent after charging every new operation. A retained win requires a strictly cheaper answer than immediate literals on the same input.

| Test | Wins over literals before → after | Profitable entries | Mean prior | Mean new | Always buy first block | Full enumeration |
|---|---:|---:|---:|---:|---:|---:|
| 162 original four-row jobs | 161 → 161 | 0 | 77.17 | 77.67 | 82.67 | 510.74 |
| 192 three-row jobs | 190 → 190 | 5 | 60.25 | 61.34 | 64.19 | 86.63 |

All prices are equivalent bits, including planning and deployment. Always buying the first block pays no screening cost. Each four-row decision rejected on structure, costing 0.5 bit more than the incumbent. The smallest remaining winning margin was 4.5 bits. The previous loss on word 80 at zero error persists. The new controller is opt-in.

| Input | Error | Prior | Best checkpoint before new fee | Actual paid answer | Net saving |
|---|---:|---:|---:|---:|---:|
| f21 | 0 | 63 | 57 | 58.5 | 4.5 |
| f42 | 0 | 66 | 58 | 59.5 | 6.5 |
| f21 | 1 | 57 | 55 | 56.5 | 0.5 |
| f42 | 1 | 60 | 56 | 57.5 | 2.5 |
| f42 | 2 | 57 | 55 | 56.5 | 0.5 |

Each of these five reached the minimum deployed price found by exhaustive enumeration. A three-row numerical decision costs three units and the original four-probe block costs nine more. Increasing the decision cost to four units makes the two smallest savings ties. The five cases were known when the rule was developed. Their identities appear only in proofs and offline tests.

## Derivation from the current data

For each row $i$ with anchor $a_i$ and coordinate $j$, a shared nonnegative residual must lie in the interval

$$
\ell_j = \max_i\max(0,x_{ij}-a_i-e),\qquad
u_j = \min_i(x_{ij}-a_i+e).
$$

If any $\ell_j>u_j$, sharing is impossible. Otherwise the cheapest feasible shared body has unary length $H=w+\sum_j\ell_j$. The price includes $3+H$ stored bits for one retained leaf, three bits per reference, header, anchors, rent and deployment work. [DeepPrice.lean](DeepPrice.lean) derives this price and checks the intervals, including negative upper bounds. The numerical test uses no search trace, prior results, case identity or learned predictor.

The critical step is showing that the search **will actually reach** this candidate. The first block has $n+1$ probes, counting the root. In reverse depth-first order a retained leaf is followed by calls to slot zero unless an adjacent merge gets priority. A merge needs two constructed rows and at least two more available. With nesting disabled or fewer than four rows, all states consume one row per descent. If any preceding node is pruned, no other completion fits in the remaining probes. [DeepRoute.lean](DeepRoute.lean) and [DeepExact.lean](DeepExact.lean) prove the first-block output equals testing the shared candidate against the incumbent. This holds at arbitrary flat lengths, including lengths beyond the development examples.

Let $V=qL+pD$ price the incumbent's code and deployment, $V_s$ the shared candidate, $f$ the decision units and $c=1+2(n+1)$ the first block units at default probe cost. Under that structural condition and with the incumbent funded, [`pays_iff`](DeepGate.lean) proves that executing the block improves total cost **if and only if** sharing satisfies the error and storage constraints, the new deployment fits after all charges, and

$$
V-V_s > p(f+c).
$$

Only the interval statistics and the predicted fee are used before committing. The algorithm then calls the existing `Single.advance` on the original frontier. Returning a directly constructed shared model would be a different experiment.

The controller pays one unit for an eligible structural decision. It pays $n-1$ more for combining row intervals when a numerical test is necessary. Rejections retain every charge. It first tests affordability, protection of a strict literal win against the assessment fee, and whether even a minimum-length shared body could repay the bill. The rule excludes positive-price continuation unless the preceding fit was bought. Zero-price and unfunded cases keep the previous policy. These work units describe abstract operations on whole rows and states. They do not measure processor time.

[`paid_improvement`](DeepGate.lean) proves that an accepted block is equivalent to strict improvement of the returned result over the prior policy. [`decoding`, `recovered` and `retained`](DeepProof.lean) establish the ledger, decoded pointwise error, all five recoveries and every retained strict win. When merging can intervene the rule abstains. Such an abstention supplies no general proof that later checkpoints are worthless.

## Is finding out worth its own cost?

On the two main sets the maximum improvement over the independent fit, even with the best legal model supplied for free, was 12 bits for four rows and 12.5 for three. The first two blocks alone cost 16 and 13 bits respectively. Thus the exhaustive lower bounds exclude every prefix of two blocks or more. This use of the exhaustive optimum is confined to verification. The live controller never sees it.

For each job let $J_i$ be the incumbent loss and $K_i$ the best continuation cost before charging the new selector. The most a perfect choice could save is $G_i=\max(0,J_i-K_i)$. For a selector charging $F_i$ on each job, even a clairvoyant decision can reduce the total only if

$$
\sum_i G_i > \sum_i F_i.
$$

[`first_floor` and `oracle_floor`](DeepEconomics.lean) handle budget-dependent pruning and later blocks in the certified regime. [`break_even` and `no_net_gain`](DeepEconomics.lean) give the aggregate test. On the 192 three-row jobs, total opportunity was **22 bits**. Even one additional work unit on every input costs **96 bits**, implying a loss of at least **74 bits** for that class of selectors. The actual controller spent 231 bits and realised all 22 bits of gross opportunity. This lower bound assumes a charge on every job, the current grammar and the prescribed traversal. It does not exclude using cheaper information already computed by the incumbent or a different search order.

## Attempts to falsify the rule

The [additional tests](deep_results/challenge.tsv) change anchors, relative offsets, capacity, price, budget and nesting. These deterministic stress tests share patterns across conditions. Counts do not represent independent statistical replications.

- Among 192 different three-row jobs at half price and capacity 99, all 45 profitable first blocks were selected, **36 with nonidentical residuals**. For instance, offsets $(0,6,3),(0,5,3),(0,5,3)$ at $e=1$ yielded a shared answer costing 60.5 versus 67 bits. Total savings after rejected assessments were 16 bits across the 192 jobs.
- Reducing budget from 28 to 27 eliminated all 45 purchases because the incumbent must still be deployable if the block fails. Capacity zero also prevented every purchase. Six previous ties became losses in the half-price three-row challenge because rejection itself costs work.
- At 1/16 bit per unit, 121 three-row inputs benefited from some continuation before metering. The rule bought only 46 blocks. For 32 additional four-row jobs with nesting enabled, seven had a profitable longer prefix and the controller bought none. Turning nesting off permitted 18 profitable purchases. These examples limit any claim of global optimality.

**Goal.** Identify profitable multi-block continuations without repeatedly paying for negative answers. **Where I stopped.** The exact candidate theorem covers the first block before merge priority changes its path. **Clues toward a solution.** The four-row case `y0` at zero error costs 95.5 before screening, 101 after the first block before the new fee and 90.5 at its best later checkpoint. **Likely unlock.** Bound when a candidate behind a merge must be reached, then compare that cost with directing the traversal toward it first. **Smallest discriminating experiment.** Freeze the 32 four-row cases and compare both orders with the decision work charged on every action, including refusals.

## Reproduction and data

Using Lean 4.16.0, `leanc` and Python 3 in this directory, run

```sh
nohup bash verify_deep.sh deep_replay > deep_replay.log 2>&1
```

The [compiled runner](DeepGrid.lean) completes each live answer before computing counterfactuals. [The independent checker](check_deep.py) enumerates all construction histories, bounded integer bodies and independent masks, checks every deployed winner and ledger, and prices all eligible continuation prefixes. Each old answer is checked against its frozen row. The replay covers 2,592 grid jobs, 192 additional jobs and 48 boundary jobs including four unfunded ones. There are 1,216 new challenge jobs. Two native runs must be identical. No random seed or training data are used.

[Raw grid](deep_results/grid.tsv) · [Three-row inputs](deep_results/fresh.tsv) · [Examples](deep_results/examples.tsv) · [Boundary comparisons](deep_results/boundary.tsv) · [Proof audit](deep_results/axioms.txt)

Costs in the tables are scaled by $q$. Divide by $q$ for equivalent bits. The `fee` field is work units. The `previous`, `result` and `forced` tuples follow [the previous format](ENTRY.md). The forced arm always charges a full numerical decision plus the first block if affordable. The path lists no-new-fee checkpoints. The paired table gives `optimum` without planning and `exhaustive` with enumeration charged.
