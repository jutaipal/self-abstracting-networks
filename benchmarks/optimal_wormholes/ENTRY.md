# Is it worth finding out whether to search?

**The paid decision pass recovered 54 of the 55 losses. All 105 previous wins survived and both ties became wins.** The one remaining loss is unavoidable for a controller that must pay extra to inspect the input and can otherwise only emit literals. The gain came from returning a useful encoding as part of the decision. A veto on the unchanged search could rescue none of the losses.

[Protocol](ENTRY_PROTOCOL.md) · [Lean controller](EntryController.lean) · [Cost of deciding](EntryChoice.lean) · [Conservative rule](EntryDecision.lean) · [Paired results](entry_results/paired.tsv) · [Verification](entry_results/verification.txt)

## The original 162 jobs

These are all 81 four-row words crossed with pointwise errors $e=0,1$ at budget 2,048 and work price half a bit. The frozen comparator is the [single-problem controller](SINGLE.md) with its paid scan. The [later checkpoint experiment](SCHEDULE.md) had 103 losses on this slice. The same legal nested grammar, storage limit, deployment charges and literal baseline apply throughout.

| Method | Wins | Ties | Losses | Mean equivalent bits |
|---|---:|---:|---:|---:|
| Immediate literals | 0 | 162 | 0 | 109.00 |
| Previous paid scan | 105 | 2 | 55 | 98.70 |
| Optimistic one-unit veto on previous method | 105 | 0 | 57 | 96.69 |
| Paid row pass alone | 161 | 0 | 1 | **77.17** |
| Continue only while a strict win over literals is protected | 161 | 0 | 1 | 85.40 |
| Remove that protection | 153 | 0 | 9 | 85.67 |
| Continue until frontier closes or funds run out | 0 | 0 | 162 | 306.23 |
| Exhaustive enumeration with planning charged | 0 | 0 | 162 | 510.74 |

The veto gets the better of the previous answer and raw output in hindsight for a nominal one extra work unit. This is deliberately favourable to a veto. Even so, returning literals after paying cannot tie them. [`veto_limit`](EntryBarrier.lean) covers this obstruction for previous strict losses. Changing what the decision computes is essential here.

Against each of the 105 previous wins the paid row pass reduced cost by **at least 8 bits**, averaging 19.67 bits saved. It also improved both ties by 33.5 bits. The guarded controller retained all 105 signs against literals, but cost more than the previous method on 14 of them. The decision pass alone and the conservative rule below agree on all 162 jobs.

## What the decision pass actually does

Let $n$ be the number of rows, $w$ the width, $q$ the price of a bit and $p$ the price of a work unit. For code size $L$ including storage rent, deployment $D$ and already charged work $C$, minimise $J=qL+p(D+C)$ subject to $C+D\le B$. Divide $J$ by $q$ for equivalent bits. Prices, the grammar and risk objective are external choices. All decisions use this input alone.

1. Read the input for $n$ units. Immediate literals use another $n$ to deploy. The public budget check reserves room for every row to use a new leaf. If this entire pass cannot be funded, the implementation emits literals. A smaller partial pass may still fit.
2. For row $r$ anchored at $a=r_0$, the cheapest possible nonnegative residual is $f_j=\max(0,r_j-a-e)$. Test it against every error interval. A coordinate below $a-e$ forces this row to remain literal.
3. Compare the literal tail price $q[2+8(w-1)]$ to $q[2+w+\sum_j f_j]+p$ for a legal leaf at default build cost. The shared header, anchor and mandatory deployment cancel. Use a leaf only on strict improvement. The decisions already specify a legal model, with each new leaf used inline and nothing retained.
4. Charge **two work units per row plus one decision** even if no leaf is useful. The same assessment provides the count of forced rows. The fitting, bound and controller charges use the repository's abstract work units. They do not measure wall time or Lean instruction counts. Repricing this pass alone at one through four units per row leaves 161 wins. Five or six units per row leave 153.

[`attainable` and `least`](EntryFlat.lean) cover arbitrary numerical leaves. [`exact_price` and `flat_optimum`](EntryCompile.lean) prove that the constructed program minimises the deployed price over all independent literal or fresh-leaf assignments. This subfamily excludes sharing and merges. The residual grammar was supplied. The method derives its parameters and use from the observations.

### Whether to enter the nested search

The prespecified rule first checks the budget and whether even the coarse lower bound can repay the pass. At an assessed checkpoint let $G$ be the deployed value minus the [forced-row lower bound](SingleFloor.lean), $A$ the excess of paid cost over the best paid checkpoint so far, and $c=p(1+2k)$ the next block's cost. Start at $k=n+1$ and double after each purchase.

[`entry_iff`](EntryController.lean) authorises a block exactly when its frontier is nonempty, the block and deployment fit, $G>A+2c$, and $J+c<J_{\rm literal}$. The first inequality comes from the earlier [interval minimax problem](SingleGame.lean). The second protects a strict win even if the next block gains nothing. Ties stop. [`wins_iff`](EntryController.lean) proves the guarded controller wins exactly when the pass was admitted and its gross saving exceeds its full charge. [`decoding`](EntryFocus.lean) covers the budget, capacity, payload and pointwise error.

The rule entered on **153** jobs and declined on **9**. Every entry increased paid cost relative to stopping after the fit. Even the best positive-length prefix of the same funded traversal cost at least 5.5 bits more than the fit on each job. The protective condition preserves a win but cannot ensure a return on further work.

### Whether to buy any assessment

After observing that result we added a **separate conservative rule**. The distinction matters because the row values are unavailable until the first paid inspection. For this choice assume a full pass fits. Before inspection, using just the public dimensions and default build prices, the largest possible gross saving from the row pass is

$$
M=n\max(0,q[8(w-1)-w]-p).
$$

The range is sharp over natural-valued data of width at least two. Constant rows achieve $M$. Rows dropping by $e+1$ from their anchor achieve zero. The theorem uses the full input domain, which is wider than the 81-word test alphabet.

Let $F=p(2n+1)$. A rejection costs $p$, and acceptance costs $F$ including the same decision. Compare with an oracle choosing immediate literals or the paid fit. For actual saving $s$, the regret of accepting is $\max(0,F-s)$ and the regret of declining is $p+\max(0,s-F)$. Their worst cases occur at opposite endpoints. [`sharp` and `optimal_choice`](EntryChoice.lean) therefore give the deterministic minimax rule

$$
\text{buy the pass}\quad\Longleftrightarrow\quad F < p+\max(0,M-F).
$$

[`choice_regret`](EntryDecision.lean) proves the executable pays these costs. At half price, $M=50$ and $F=4.5$ equivalent bits. Every original job buys the pass. After fitting, the conservative rule protects the paid fit itself. For a block with possible improvements $[\ell,G]$ this requires $c\le\ell$. Since zero improvement remains possible, it declines every positive-price block. At zero price it uses the guarded traversal. Thus the first choice depends on dimensions and price, the actual encoding depends on the data, and the guarded variant also uses the data to decide about deeper search. Neither rule knows the future best checkpoint.

## Why one loss remains

Word 80 at $e=0$ has rows $[x,x-1,x]$ with $x=10,20,30,40$. No nonnegative residual can generate any of them. The [Lean proof](EntryBarrier.lean) checks all 881 construction states to certify a minimum eight tag bits for a completed four-row program, even allowing nesting. This leaves at least $1+32+64+8=105$ bits and at least four deployment units. The common four reads bring immediate output to **109 equivalent bits**. The paid decision costs nine more units, yielding **113.5** versus 111.5 previously.

Any positive extra charge loses here. If an uninspected controller can only emit literals, bypassing inspection for the whole identical public metadata class also forfeits 24 previous wins at $e=0$. [`common_entry_limit`](EntryBarrier.lean) makes that assumption explicit. Both [`focus_exact`](EntryFocus.lean) and [`focus_choice`](EntryDecision.lean) certify the exact exceptional pair. A free informative flag, a different grammar or an encoder that fuses useful tests into an already paid read changes the problem.

## Falsification and limits

- **Exhaustive comparisons.** The independent enumerator checks all binary row assignments and every full construction history with bounded integer bodies. Each four-row exhaustive run pays for four reads and 881 states before deployment. Charging that work makes the conservative answer cheaper on all 162 jobs. Ignoring planning, the direct model minimises deployed price on only 21 jobs, missing by 2.43 equivalent bits on average. At zero work price and budget 2,048 the guarded traversal matched the exhaustive minimum bit count on all 162.
- **Additional inputs.** On [192 three-row jobs](entry_results/other.tsv) using four different row patterns, new anchors and $e=0,1,2$, the conservative rule won 190 times against literals. The best paid prefix after fitting improved five jobs by 2 to 8 bits. All five repeated the same residual in all rows. For example, `f42` at $e=0$ could drop from 66 to 58. The five-row example with nesting disabled also benefited, dropping from 122 to 118.5. Stopping after the fit can miss genuine sharing.
- **Expensive decisions.** At four bits per unit and a sufficient budget the conservative controller declined all 162 assessments. Each paid rejection lost four equivalent bits. At the minimum budget of eight units no assessment fits and the public budget fallback ties literals. A rule that pays to decide cannot reproduce free abstention.
- **Scope.** The finite tests include all permutations of the specified patterns. Repeated orders, prices and tolerances are correlated. There are no learned parameters, random samples, historical inputs or statistical generalisation claims. The conservative objective was added after the protocol results and needs independent testing on other families.

## Next discriminating experiment

**Goal.** Identify profitable sharing from the current input before committing to a costly traversal. **Where I stopped.** The available bound limits possible savings from above. It does not guarantee a positive return. **Clues toward a solution.** The five missed cases share residuals. **Likely unlock.** Derive a concrete reuse witness during the paid pass and price the cost of finding, checking and encoding that witness. **Smallest discriminating experiment.** Compare identical residuals with one-row perturbations and matched nonrepeating rows under the same costs. Require positive net gains on repeats and charge every unsuccessful attempt.

## Reproduce

With Lean 4.16.0, `leanc` and Python 3 in this directory, run

```sh
nohup bash verify_entry.sh entry_replay > entry_replay.log 2>&1
```

[The runner](EntryGrid.lean) receives individual problems. A separate offline traversal records every affordable prefix after the live answers. [The checker](check_entry.py) uses the frozen [prior outcomes](single_results/grid.tsv) only for paired scoring. It checks all 2,592 grid jobs, 48 boundary and reference jobs including four unfunded ones, and 192 additional jobs. Each compiled run is repeated byte for byte. [The audit](entry_results/axioms.txt) covers 55 new theorems, with only standard Lean dependencies. The enumeration is deterministic, so there is no random seed.

[Grid](entry_results/grid.tsv) · [Boundary cases](entry_results/examples.tsv) · [Additional inputs](entry_results/fresh.tsv) · [Previous versus current](entry_results/paired.tsv)

Raw arm fields are slash-separated in order of code bits including rent, deployment, stored bits, built count, retained count, planning paid, setup, blocks, slots, unused slots and total scaled cost. Path entries give bits, deployment, cumulative unused slots and the empty-frontier flag. Divide scaled costs by $q$. In the paired tables `choice` is conservative, `guarded` uses the data-dependent continuation rule, and `blocks`, `bits` and `model` describe the guarded arm. `best_positive` excludes the empty prefix. `hindsight` also allows immediate literals. `optimum` excludes planning and `exhaustive` charges the complete enumeration.
