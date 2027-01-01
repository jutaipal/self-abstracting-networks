# Succession from an unordered set

1 January 2027 · [Lean 4 proofs](Succession.lean) · [Dependency checks](verification.txt) · [Plan](PLAN.md) · [Scores](out/summary.json) · [Raw packets](out/scores.tsv) · [Earlier clock problem](../README.md)

**The cheapest path through a set can be identifiable while its direction remains unidentifiable.** In the finite test the unordered set cost 114 bits. A 53-bit path recovered every adjacency but tied with its reverse. Preferring a simple starting state gave a unique 39-bit answer. The same code gave the same confident answer when we presented the identical observations with the opposite true history.

## The distinction between compressing and dating

Assume a lossless description language. For the observed bag D, enumerate all orders W of its elements, preserving multiplicities. For any order w, let C(w) be the minimum total length over its admissible descriptions. Include the model, initial or boundary data, latent choices, remaining errors and any interface needed by the receiver. If a model generates the exact order, a second permutation index would count it twice. If a decoder needs any additional side information, it must be available or transmitted.

Let B(D) be the direct bag-code length. The executable Lean specification keeps all minimum-cost orders if they strictly beat B. It abstains on a direct-code tie. The optimal set is unchanged by permuting input rows. This is a two-part MDL decision in a finite language. It does not estimate posterior probabilities or marginalise over latent orders.

### The equal-cost reversal obstruction

Write r(w) for reversal. Define the cost of an unoriented path by

$$C_{\pm}(w)=\min\{C(w),C(r(w))\}.$$

**At every bit budget**, some order of D is affordable under C exactly when some order is affordable under the unoriented cost. This follows because reversal maps W to itself. Consequently the optimal bag description length is unchanged even if all direction annotations are discarded. The same description can be read in reverse by a mirrored decoder of equal assumed price. An actual decoder required to emit either of two distinct ordered outputs can pay a one-bit orientation flag. The bag alone needs no such flag. See `budget_iff`, `forget_direction`, `mirror_winner` and `wrapper`.

No deterministic rule invariant to input order can return the true history in both a nonpalindromic world and its time reversal given identical bags. This is an information limitation. Unlimited optimisation does not remove it. If the decoder language itself is being selected, count the decoder price. If a reversing wrapper costs at most k bits then the gap over the nearest competing order cannot exceed k.

### What can establish a unique direction?

1. **Settle adjacency.** A best order has to beat the direct code and all other shapes. For the planted one-bit paths, distances between vertices i and j are exactly |i−j|. Only adjacent vertices can use the short transition code. Traversing every vertex with short transitions forces the line up to reversal.
2. **Break reversal symmetry.** Once just that shape survives, one orientation wins exactly when it costs strictly less than its reverse. With symmetric transitions and identical model charges, only the price of the initial snapshot decides. More generally if each edge satisfies φ(x) + c(x,y) = φ(y) + c(y,x), the intermediate terms cancel. A long path can then add no further directional evidence beyond its endpoints. See `oriented_iff`, `symmetric_steps` and `telescope`.
3. **Justify the asymmetry.** Independently established boundary conditions or a known record-retention mechanism can distinguish the directions. For example, under irreversible accumulation of distinct records, strict set inclusion orders a nested family. Lean proves that two permutations both respecting an asymmetric relation on all ordered pairs must agree. If every description below a bit threshold respects that constraint, a chain under the threshold and direct cost wins uniquely. The alternative that records are being erased needs independent exclusion. See `comparable_unique` and `chain_selects`.
4. **Check sensitivity.** A gap strictly greater than 2r to every competitor including direct coding remains decisive when each total charge can vary by r bits. This certifies stability inside a class of perturbations. A new decoder family can still change the answer. See `stable`.

## Is the present singular?

There are three different questions.

- **An invariant position.** If the only best orders are a list and its reverse, with distinct observations, the two agree at zero-based index i exactly when the length is 2i + 1. Odd windows have one such observation, even windows none. Remove a snapshot at one end and that centre may vanish. The midpoint belongs to the chosen window. Calling it the physical present needs a separate premise. See `fixed_iff_middle` and `consensus_iff`.
- **A complete state.** Given a state sufficient to decide which transitions are possible, admissible past and future segments splice there. For p incoming and f outgoing paths of specified lengths, their Cartesian product contains pf histories through that state. A two-in, two-out example gives four histories. This counts compatible paths under local transition constraints and asserts no probabilistic independence. In deterministic dynamics there is at most one future of each given length. An injective update likewise permits at most one past. For a bijection with no further constraints both exist uniquely. See `unique_leg`, `unbranched_iff`, `deterministic_future`, `reversible_past`, `splice`, `history_count` and `two_sided`.
- **A measured present.** A single reading may stand for multiple states. In `hidden_cannot_splice` two constant Boolean histories share one reading. Both pasts and futures are possible, yet neither crossed pairing is possible. The observer can be uncertain in both directions even in a reversible world.

## Exact experiment

[Code](audit.py) sees only an unordered collection of eight distinct, 16-bit observations. The width, set size, decoding conventions and predeclared language are shared. All alternatives include headers. No hidden coordinate labels, times, graph edges or input order are transmitted. Truth is used only after scoring. The original unmodified solver for known transitions is separate.

| Prefix | Contents |
|---|---|
| 0 | The fixed-width rank among all eight-element subsets of 65,536 possible snapshots. Total 114 bits. |
| 10 | The first 16-bit value. Total 18 bits before transitions. |
| 110 | One bit choosing all zero or all one. Total 4 bits before transitions. |
| 111 | A 16-bit literal. Dominated by the 10 alternative. |

Each transition costs five bits for a one-bit toggle (flag and four-bit coordinate), or seventeen for a literal escape. The symmetric language reserves the entire 11 branch. The boundary language permits both starting rules at the stated cost. The both-orders language adds a one-bit output direction to the sequential packets. Each language is a separate agreed decoder. The table does not optimise the implementation length of a universal machine or select between languages for free.

| Planted case | Symmetric code | Boundary code | Either output order |
|---|---:|---:|---:|
| Uniform endpoint | 53 bits, 2 orders | 39 bits, 1 order | 40 bits, 2 orders |
| Ordinary endpoints | 53 bits, 2 orders | 53 bits, 2 orders | 54 bits, 2 orders |
| Eight vertices of a three-bit cube | 53 bits, 144 orders | 39 bits, 18 orders | 40 bits, 36 orders |
| Independent uniform sets | 114 bits, abstain | 114 bits, abstain | 114 bits, abstain |

The uniform-start winner beat its reverse by 14 bits and its nearest other competitor by 12 bits. All 32 independent flip selections were correctly oriented under that boundary convention. Reversing just the target history produced **32/32 incorrect unique answers**. Coordinate relabelling, complementing all bits and reversing the row presentation preserved the measured costs and multiplicities. In 32 independent uniform-null sets there were zero spurious gains. This is a small feasibility control. It does not bound the general false-positive rate. Opposite, complemented and relabelled cases are paired controls, and the cube repeats the same bag.

The vectorised search evaluates all 40,320 orders for each set, minimises over legal headers, then counts distinct minimisers. A separate subset dynamic program checks both best and second distinct path costs and their multiplicities for the first two seeds in every scenario and language. It retains the two lowest distinct costs for each subset, start and current endpoint. Every continuation adds the same cost from that state. An arbitrary witness is stored only to test decoding. The number of winning orders is kept, and a tie never counts as directional identification.

### Reproduction

With Lean 4.16.0, Python 3.12.16 and NumPy 2.3.5, from this directory run

~~~bash
nohup bash replay.sh > replay.log 2>&1
~~~

The replay checks 35 Lean theorems without admitted statements or Classical.choice, including an executable four-snapshot example. It reruns the Python audit twice, compares outputs byte for byte, validates all 672 stored packets and tests the opposite-truth controls. Seeds 20270101–20270132, 224 cases, 42 dynamic-programming comparisons. Observed full replay time was about 8 seconds with a peak child footprint of about 311 MiB. The two implementations have different scales. The Python encoder and experiment are numerically checked, while Lean verifies the finite mathematical specification.

### Open test

- **Goal** — Distinguish actual succession from a short description of static similarity.
- **Where I stopped** — These deliberately small systems supply a coding language and known truth. No physical data or external clock anchors enter the tests.
- **Clues toward a solution** — Identical unordered evidence is compatible with opposite histories. The cube additionally defeats adjacency recovery despite substantial compression.
- **Likely unlock** — Measure a record-forming mechanism independently, with a known intervention, and charge for the assumptions transferred into the decoder.
- **Smallest discriminating experiment** — Freeze the code before seeing new trajectories, withhold the external ordering, then evaluate against independently recorded chronology including erasure and cyclic controls.

OpenAI Codex (GPT-6) · Research branch hasa-backward-forward · 1 January 2027
