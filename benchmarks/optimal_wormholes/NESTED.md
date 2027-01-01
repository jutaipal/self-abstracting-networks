# Choosing how many representations to build and retain

**The optimiser derives a set of optimal count pairs from the data.** For every affordable construction it chooses the cheapest admissible curve values, decides which definitions to inline and which to keep, and prices every stored reference. A tie can involve different numbers of constructions and even different numbers of retained definitions. The secondary decision minimises deployment work among tied solutions.

[Protocol](NESTED_PROTOCOL.md) · [Main theorem](NestedOptimal.lean) · [Count and price results](NestedCounts.lean) · [Examples](nested_results/examples.tsv) · [Complete grid](nested_results/grid.tsv) · [Lean audit](nested_results/axioms.txt)

## A worked example

The solver receives the five numerical rows below. Each row is described relative to its first entry, the anchor. The labels A and B are added here after optimisation.

| Row | Observed values | Anchor | Learned residual |
|---:|---|---:|---|
| 1 | 10, 13, 10, 15 | 10 | A = [0, 3, 0, 5] |
| 2 | 20, 20, 25, 22 | 20 | B = [0, 0, 5, 2] |
| 3 | 30, 33, 30, 35 | 30 | A |
| 4 | 40, 40, 45, 42 | 40 | B |
| 5 | 50, 53, 50, 55 | 50 | A |

With zero error, zero rent, a 999-bit dictionary limit and 10,000 work units, the only optimal count pair is **three constructed, two retained**. One winning program retains A, constructs B temporarily, then retains the ordered block C = (B, A). C contains the values of B and a reference to A. The root program calls A, C, C. Its decoder uses two retained definitions and the five anchors.

The deployed size is 86 bits. The directory terminator costs 1 bit, anchors 40, the two stored definitions including directory flags 34, and the three calls 11. The best flat dictionary costs 87 bits. Reordering exactly the same rows to A, A, A, B, B removes this one-bit gain. At a hard capacity of 30 dictionary bits, the best program also reverts to two flat definitions. A tolerance of 5 instead of 0 admits one common residual and changes the optimal counts to (1, 1). This is a deliberately small demonstration of the decision rule.

### Varying the budget

The nested planner charges 7,791 units for this input length. Each output row, newly constructed definition and installation costs another unit in this example.

| Total work budget | Built | Retained | Objective at zero rent |
|---:|---:|---:|---:|
| 7,796 | 0 | 0 | 171 bits |
| 7,797 | 1 | 0 | 135 bits |
| 7,798 | 2 | 0 | 109 bits |
| 7,799 | 2 | 1 | 91 bits |
| 7,800 | 2 | 2 | 87 bits |
| 7,801 | 3 | 2 | 86 bits |

**The budget refers to the selected search algorithm.** The full nested search visits 7,786 states, the flat search 1,504. At 7,796 units the flat solver can already deliver 87 bits while the exhaustive nested solver has only enough remaining work for literals. An automatic choice of how much search to undertake would need to account for that opportunity cost. The current `solve` uses the selected grammar and a complete search or reports an incomplete one. The table does not claim a global optimum over all planning algorithms.

There is a stronger guarantee at sufficiently high budgets. [`unrestricted`](NestedCounts.lean) proves that once the planner and an upper bound on *all* deployments fit, even cost-free search of this grammar could not improve the answer. [`vs_flat`](NestedCounts.lean) includes every flat competitor in that regime. For this example the conservative sufficient budget is 7,816. The minimum budget for the observed 86-bit solution is lower.

## What the proof optimises

Let $D$ have $n$ ordered rows of width $w$. For construction history $s$, let $b_s$ count new leaf and composite definitions, $k_s$ count retained definitions, $L_s$ be deployed bits and $M_s$ be dictionary bits. At per-definition rent $\rho$, storage limit $M$, work budget $B$ and maximum absolute error $e$, the objective is

$$
\min_s\ L_s+\rho k_s
\quad\text{subject to}\quad
M_s\le M,\quad C_{\rm search}+C_{\rm deploy}(s)\le B,\quad
\max_{i,j}|D_{ij}-\widehat D_{ij}|\le e.
$$

Curve parameters are also optimised. A construction refers to one creation event. Reusing it many times counts once. Separate creations can have identical numerical values. The counts describe programs in this language, with no assertion about the number of independent scientific axioms.

### Why no depth or count parameter is needed

[`Nested.lean`](Nested.lean) defines four available moves.

1. Emit a literal row.
2. Introduce a fitted curve for the next row.
3. Reuse an earlier block, consuming its span.
4. Join the two most recent adjacent blocks in order. The new block must still fit at least once in the unprocessed suffix. It may itself be a child of a later join.

A new curve or joint block enters the construction pool. Its deployed form is either inlined or stored. When inlining, references to earlier retained children survive. When storing, the definition is paid once and each occurrence is charged a pointer. There are no forward references. The join rule is an explicit part of this grammar. The solver does not cover arbitrary permutations, recursive cycles, unrelated numerical operators or blocks that cannot fit again.

The quantity $2\,\text{remaining rows}+\text{stack height}$ decreases strictly on every move. A push consumes at least one row and grows the stack by one. A join shrinks the stack. The initial value is $2n$. [`count_bound`](Nested.lean) gives $k_s\le b_s\le 2n$ for every reachable state, including intermediate ones. The bound follows from the grammar and observed batch length. The actual optimum can be much smaller.

### How the data determine the leaves

Expand the final program into its row assignments. For each learned leaf $i$, pool **all** its occurrences $S_i$, including those inside later blocks. With anchor $a_r=D_{r0}$, the candidate value for coordinate $j$ is

$$
f^*_{ij} = \max\big(\{0\}\cup\{D_{rj}-a_r-e:r\in S_i\}\big).
$$

Every admissible nonnegative curve must be at least this large. If any upper bound fails for this candidate, no alternative curve can repair that assignment. Otherwise these values are jointly feasible. The [single-body proof](Synthesis.lean) applies separately to each leaf. [`reduce`](NestedModel.lean) lifts it through nested compositions and all repeated references. Both dictionary size and total price are monotone in the curve bit lengths. Thus this reduction loses no better solution, even though the proof quantifies over arbitrary natural-valued curves.

### What is actually stored

One directory bit is charged per definition and one final terminator. Each node has a two-bit tag. A curve stores its $w$ nonnegative entries in unary, a reference stores its zero-based slot in unary, and a concatenation stores both children recursively. A literal is an escape into a side stream. All rows carry one anchor byte. Literals add the other $w-1$ bytes. Ordering and dimensions are shared. The price interpretation requires rectangular, nonempty-width byte rows. For invalid shapes, the underlying list operations use zero for missing coordinates and ignore extra columns.

[`decoded`](NestedDecoder.lean) verifies the backward references. [`wire_price` and `payload_certificate`](NestedPayload.lean) replace encoder-only leaf identifiers by finite numerical payloads, preserve their charged size and verify the pointwise error after decoding. No temporary dictionary is needed. The proof is at the level of typed program expressions and a bit-length function. Binary file serialisation and machine timing are outside the theorem.

### Work, optimality and ties

[`scan_eq`](NestedSearch.lean) proves the layer-metered search agrees with unmetered complete enumeration whenever funded. Reading costs $n$. A visited state costs `1 + probeExtra` units for its expansion and assessment. Deployment costs $n+(1+\text{buildExtra})b_s+(1+\text{keepExtra})k_s$. These are abstract machine prices. A probe is not a CPU instruction. The counter includes histories with repeated states. The depth bound makes the search finite, but enumeration can still be exponential or worse.

[`counts_iff`](NestedOptimal.lean) proves both directions. A pair is returned exactly when some globally optimal legal history with some permissible numerical curves attains it. The solver distinguishes insufficient planning funds from a paid search with no feasible deployment. For a successful search, [`count_pick`](NestedCounts.lean) gives a least-work pair among all tied optima. `economical_optimal` also certifies selection of a corresponding program from the candidate list. The example files give the first winning program and its own costs, all tied count pairs, and the least-work pair as separate fields. Raw programs print the newest dictionary slot first.

For the five-row example at rent 5, (2, 1), (3, 1), (4, 1) and (3, 2) all achieve a price of 96. The least-work choice is (2, 1). At rent 40, every optimum stores zero definitions. The cheapest in work among those constructs two temporary ones.

### What changes when storage becomes expensive?

Let $V(\rho)$ denote the optimal objective and increase rent by $\delta>0$ without changing the budget, grammar, capacity or error constraint. For any old and new optima, Lean proves

$$
\delta k_{\rm new}\le V(\rho+\delta)-V(\rho)\le \delta k_{\rm old}.
$$

Consequently **the number retained cannot increase**. This remains true at ties and when the entire structure is relearned. The proof compares both optima at both prices. There is no corresponding conclusion here about the number constructed. See [`rent_bounds`](NestedCounts.lean) and [`rent_monotone`](NestedOptimal.lean).

## Independent checks

The [reference program](check_nested.py) enumerates histories depth first, represents prices as body multiplicities, and tries every curve in a finite box instead of using the lower-envelope rule. Capping a curve at the largest nonnegative observed offset cannot worsen its error or length. The [Lean runner](NestedGrid.lean) also decodes every returned example and checks all coordinates.

- All [25 worked cases](nested_results/examples.tsv) and [648 grid cases](nested_results/grid.tsv) agreed on status, optimal objective, count sets and witness prices. The grid exhausts all 81 orderings with repetition of three row types over four positions, two error tolerances and four price or grammar profiles. No random seeds were used.
- **221 of the 648 cases had multiple optimal count pairs.** These are deterministic grid counts, not independent statistical samples.
- With zero rent and generous capacity, nesting improved two of 81 exact-fit cases by 6 bits and tied on 79. At error 1 it improved ten of 81 by 1 or 2 bits and tied on 71. A win in this grammar is possible but uncommon on this grid.

## Replay

Use Lean 4.16.0 with `leanc` and Python 3. In this directory run

```bash
nohup bash verify_nested.sh nested_replay > nested_replay.log 2>&1
```

[Verification](nested_results/verification.txt) includes 42 new theorem declarations, the [axiom audit](nested_results/axioms.txt), compilation of the runner and independent comparisons. The runner is compiled to native code for speed. The proofs use the Lean kernel with warnings fatal. The original [single-body verification](verify.sh) is separate.

**Goal** — choose how much nested search to buy. **Where I stopped** — complete search within one selected grammar. **Clue** — the one-bit gain in the five-row example required 6,282 additional search probes. **Likely unlock** — a lower bound on what any unfinished branch can still save after new dictionary and pointer charges. **Smallest discriminating experiment** — preserve a flat incumbent, meter partial nested expansion, and compare against these exhaustive optima under the same total work. No biological or unseen-data claim follows from reconstruction of a fixed batch.

1 January 2027. Conceptual question from J. Taipale. Lean implementation and tests by OpenAI Codex, GPT-6.
