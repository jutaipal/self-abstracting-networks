# Stopping abstraction on one problem

**Buy another block when $G>A+2c$ and it fits the budget.** Here $G$ bounds how much cheaper the current model could still become, $A$ is the loss already incurred relative to the best earlier checkpoint, and $c$ prices the next block including the decision that follows it. Equality stops. The rule needs only the current problem, its incumbent and one running minimum. It stores no historical traces.

[Protocol](SINGLE_PROTOCOL.md) · [Minimax theorem](SingleGame.lean) · [Live algorithm](SingleController.lean) · [End-to-end guarantee](SingleGuarantee.lean) · [All comparisons](single_results/comparison.tsv) · [Verification](single_results/verification.txt)

## What is optimised?

Keep the [nested grammar](NESTED.md), storage limit and coordinate-wise error tolerance $e$. Let $L$ be code size including dictionary rent, $D$ deployment work and $C$ planning work already paid. At every checkpoint

$$
v=qL+pD,\qquad J=v+pC,\qquad C+D\le B.
$$

Use $q>0$, $p\ge0$. Divide by $q$ for equivalent bits. The price $p/q$ and the decision to minimise worst-case regret are external choices. A hard budget alone leaves the value of unused work unspecified. At zero price the aim is the smallest affordable model.

Let $m$ be the smallest $J$ observed so far, including immediate literal output. Define $A=J-m$ and $G=v-F$, with $F$ a lower bound on every feasible model's $v$. A new incumbent can only lower $v$. The observed reduction $x$ after a block with price $c$ updates the state by

$$
A'=\max(0,A+c-x),\qquad G'=G-x.
$$

### Why the factor of two?

Consider every continuation with $0\le x\le G$, including a long plateau or a sudden fall to the floor. Regret is the extra paid loss compared with a clairvoyant choice of the cheapest checkpoint along the same trajectory.

* Stop now. The worst future is an immediate fall to the floor. Its regret, including past opportunities, is $\max(A,G-c)$.
* Buy the next block. The worst observation for the subsequent decision is zero improvement. This increases past regret to $A+c$ and leaves $G$ unchanged.

[`game`](SingleGame.lean) proves the necessary and sufficient regret ceiling, allowing the next action to depend on every observed reduction. For remaining block prices $c::s$ the recursion is

$$
W(A,G,[])=A,\qquad
W(A,G,c::s)=\min\{\max(A,G-c), W(A+c,G,s)\}.
$$

For nondecreasing prices, if $A+c\ge G-c$, further search can already cost at least the stopping risk. Otherwise the next worst stopping opportunity costs at most the present one, since later blocks cost at least $c$. This yields the threshold without computing the whole recursion. [`minimax`](SingleGame.lean) proves that the threshold attains precisely the feasible regret ceilings for this interval game. Worst-case ties can admit other optimal policies.

**Scope.** The interval game deliberately includes returns that the particular grammar may never attain. Its minimax claim applies to that uncertainty set and a prescribed checkpoint schedule. [`single_problem`](SingleGuarantee.lean) separately bounds regret of the real executable against hindsight on the entire funded traversal, including the option to skip scanning. Neither guarantee identifies the best possible traversal or ensures a lower mean cost for every input.

## What is learned, and who pays?

The input contains $n$ rows of width $w$. Each row stores its anchor. A nonliteral residual is nonnegative. If an observed coordinate plus $e$ is below its anchor, that row must be literal, even through nested references. [`compulsory` and `sound_floor`](SingleFloor.lean) derive the bound for $r$ forced rows

$$
F=q[1+8n+8(w-1)r]+pn.
$$

The size-only version sets $r=0$. Ignoring further unavoidable tag costs makes this bound conservative. The solver learns $r$ from this job and updates the remaining gap and historical minimum after each block. There is no fitted distribution, offline training pass or held-out trace input.

| Operation | Charged work |
|---|---:|
| Read input, initialise literal incumbent and test entry from dimensions | $n$ |
| Optional extra pass for forced literals and first decision | $n+1$ |
| Block of $k$ slots including prefix bounds | $2k$ at default prices |
| Update the statistic and decide again | 1 per block |
| Deployment | $n$ plus construction and retention work |

The entry test uses the coarse gap and counts the whole scan plus the first block as the initial purchase. An unaffordable or declined purchase returns the literal program if even that deployment fits. Once the scan has been purchased, the rule can still stop immediately and pays its fee. The scan cannot raise the worst-case envelope compared with the combined first purchase, by [`scan_risk`](SingleGame.lean). Its average benefit can be negative.

The first block has $n+1$ slots. Later blocks double. Every slot is prepaid even if the frontier empties during the block. Only winners that fit after the complete payment can replace the incumbent. [`no_free_probe`](SingleController.lean) proves the ledger, [`complete`](SingleBlock.lean) covers an empty frontier, and the decoded output is checked at each checkpoint. All charges are abstract operations. The cost of a probe in seconds can depend on the input and model. The horizon recursion and the exhaustive references run only in the proofs or evaluation.

## Results

[Five-row case](single_results/examples.tsv) at half a bit per unit, exact error and $B=20{,}000$. The rule bought blocks of 6, 12 and 24 slots. It used 5 read units, 6 scan and initial decision units, 84 probe units and 3 further decisions. Its 89-bit program cost another 10 units to deploy, so total paid loss was **143 equivalent bits**. Literal output cost 176, hindsight stopped one block earlier at 125, and exhaustive enumeration cost 3,986.5. At zero price the solver completed the frontier and matched the 86-bit exhaustive optimum in 773 planning units versus 7,791. At four bits per unit it skipped the scan and used literals.

**Grid.** The 81 four-row words were crossed with $e\in\{0,1\}$, four budgets, four prices and scan on or off. All 5,184 live decisions plus 96 boundary and example decisions were checked. Each job was solved alone. Repeated orders and tolerances are correlated. This is a deterministic finite benchmark.

Mean paid loss in equivalent bits over the 162 word and tolerance pairs per price with $B=2{,}048$ follows. Hindsight selects the cheapest paid checkpoint including literal output. Full keeps buying blocks until the frontier closes or the next one is unaffordable. Exhaustive pays for all 881 states and four input reads before deployment.

| Price | Literal | No scan | Paid scan | Hindsight | Full | Exhaustive |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 105.00 | 64.99 | 64.99 | 64.99 | 64.99 | 64.99 |
| 1/16 | 105.50 | 81.67 | 79.80 | 73.63 | 98.86 | 120.71 |
| 1/2 | 109.00 | 102.27 | 98.70 | 95.80 | 330.00 | 510.74 |
| 4 | 137.00 | 137.00 | 137.00 | 137.00 | 1819.06 | 3629.53 |

* At zero price all 162 paid-scan runs matched the unrestricted exhaustive minimum. Mean planning cost was 535.41 versus 885, including 86.60 unused slots on average. The earlier per-probe certificate spent less work here.
* At half a bit per work unit the paid rule used 41.28 planning units, including 6.98 for learning and decisions. It matched hindsight 105 times. Mean regret was 2.90 equivalent bits, maximum 18.5, versus a conservative ceiling of 39. It lost to immediate literals on 55 inputs, all at $e=0$.
* The scan beat skipping it on 65 jobs and lost on 97. A post-protocol control replayed identical paid blocks with the scan result hidden. Its mean loss was 104.77. Revealing the information improved 65 decisions, all with forced rows, and tied the other 97. The gross gain of 6.07 bits fell to 3.57 after the five-unit scan at this price.
* At $B=40$ the paid first block found no improvement and a second block could not fit. Its mean loss at half a bit was 116.97 versus 109 for literals. At $B=200$ and price $1/16$, skipping the scan won on all 162 jobs. These failures are preserved in the raw comparisons.

## Validation and remaining question

The [checker](check_single.py) independently enumerates program histories and bounded numerical bodies with the earlier [reference](check_nested.py). It checks the paid ledger, every visible checkpoint, the choice of stopping time, hindsight and the regret bound. It also builds all observation branches of 3,168 small three-block games, with 288,288 possible return paths. In every game the optimal first action set contained the Lean choice and the worst regret matched. No random sampling or fitted hyperparameters are used.

The goal of choosing the best schedule itself remains open. Fixed prepaid doubling wastes slots and can exclude a useful last partial block. The $B=40$ cases isolate this issue. A candidate extension is to solve for the final block size while charging for that calculation. The smallest test is to compare paid partial blocks on the same 162 cases with unchanged traversal and literal fallback. The present minimax theorem uses nondecreasing prices, so a cheaper final block would need the general recursion or a new proof.

### Reproduce

Use the pinned [Lean toolchain](lean-toolchain), its C compiler and Python 3.10 or newer. From this directory run

```sh
nohup bash verify_single.sh single_problem_replay > single_problem_replay.log 2>&1
```

The script compiles with warnings fatal, audits all 38 new theorems, runs each table twice and compares the bytes. [Grid](single_results/grid.tsv) and [examples](single_results/examples.tsv) record the live result and a separately generated path of `bits/deploy/unused/complete` entries. The `bits` field includes rent. The `comparison.tsv` loss fields are integer multiples of $1/q$ bits. Blank exhaustive losses mark an unaffordable scan and deployment. `learning` covers the extra scan, initial decision and subsequent update charges. `paid` also includes input and all prepaid probes. `bound` evaluates the worst-case cutoff envelope on the available prefix. `blinded` hides the forced-row count while retaining the same scan cost. [Game table](single_results/game.tsv) · [Theorem audit](single_results/axioms.txt).
