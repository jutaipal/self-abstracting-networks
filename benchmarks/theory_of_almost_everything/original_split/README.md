# What the first binary distinction buys and what it costs

[Strict no-nesting and bounded-nesting follow-up](flat/README.md) removes free bundling from the admissible language, tests a system with no selector, and proves the caps for this original fifteen-record code. The results on this page retain their original assumptions.

**A binary split gives us a one-bit answer. Keeping only that answer compresses the state when the full state would cost more. An error is unavoidable precisely for a question that still distinguishes states we merged.**

[Split.lean](Split.lean) · [Covers.lean](Covers.lean) · [Binary.lean](Binary.lean) · [Economy.lean](Economy.lean) · [Verification](verification.txt) · 1 January 2027

## What is the original split?

We take it to be the first yes/no question about a finite set of possible states. Both outcomes occur. The [earlier finite question study](https://github.com/jutaipal/self-abstracting-networks/blob/38862f1892ae13bd8088bf4d415f58c1aee10e39/adversarial_self_abstractor/proofs/finite_projection/FINITE_QUESTIONS.md) considers what further questions can recover. Here we count mistakes, feasible local rules and transmitted bits separately.

Moving from one undifferentiated group to two groups **adds** information. Moving from a detailed state to just its group **discards** information if the group has more than one member. A reversible split with the details kept can preserve the state perfectly. When the state space has two elements, a genuine binary split is itself reversible.

Take four states 00, 01, 10, 11. Retain only the first digit. A decoder answers the first-digit question perfectly. No decoder can guarantee the second digit. If each state occurs once, the best full reconstruction is right twice and wrong twice. Together the two digits reconstruct everything. One rule can read both.

### General result

Let q map n distinct states to two nonempty cells. A deterministic decoder of the label can return at most two different states. Returning any actual representative of each cell attains the bound. Thus, for one trial per distinct state, the minimum number of wrong reconstructions is **n − 2**. This is a count over a complete finite set. An empirical error rate for a skewed sample can be very different.

- For a target f, a perfect decoder exists exactly when q(x) = q(y) implies f(x) = f(y). The reverse direction constructs the decoder by evaluating f on the two representatives. See `exact_iff` and `unavoidable`.
- For n > 2, every exact fixed-width code needs at least two bits per record. If H bits describe the shared cut and decoder, the labels for N records cost H + N bits. H < N suffices to beat any such exact per-record code in payload. This comparison gives up exact state recovery. It places no lower bound on joint compression of a structured sequence. See `capacity`, `sharp`, `width_bound` and `saving_and_error`.
- The conclusion assumes the decoder sees the tag alone. If it also sees independent side information, test which states agree on **all** its inputs. A further transformation of the tag alone cannot recover distinctions already erased.

## What makes one rule sufficient or two necessary?

A holistic description can begin with a finite relation R. A row is a case to cover. A column is an admissible local rule or theory. An edge means that the rule meets the requirement for that case. The criterion may concern accuracy, resources or both. No distance function is required. If the row and column domains and the edges are preserved, a rule presentation and the complete graph have identical feasible counts (`extensional`). They can cost different amounts to describe.

| Information available to choose a rule | Exact condition |
|---|---|
| No routing information | One column covers every row. |
| Only the first bit | Each cell has at least one column covering every row in it. Exactly two are necessary if this holds and no column covers the whole set. |
| Only the first bit, a cell has no common column | Any number of extra columns fails. The chooser cannot tell which row inside that cell it received. |
| Access to the whole input, decidable acceptance | Two suffice exactly when the union of two columns covers the rows. They are necessary if no one column suffices. |
| General k with free deterministic dispatch | Give a cover by k columns and exclude all smaller covers. Finding k rows such that no rule covers two of them certifies the lower bound, when such witnesses exist. |

The tests above count rules on a nonempty domain, under fixed admissibility conditions. They are proved in `one_iff`, `tag_iff`, `exactly_two`, `more_cannot_repair`, `pair_iff` and `witness_bound`. Pairwise agreement alone fails. With acceptable sets {A,B}, {B,C}, {A,C}, each pair shares an answer and the three together share none. Two answers suffice (`local_agreement_trap`).

For any k ≥ 2, consider states (i,b) where i has k possible values and b is a bit. The required answer is i. Ask first whether i = 0, then whether i = 1, and continue to the last default. Every question is binary and the first is essential to this chain. Each of k leaves can forget b. Each distinct i requires a different constant answer. This attains and proves the lower bound for every k (`binary_optimum` and `root_matters`). On a fixed six-state domain, changing just the question can require one, two or three answers (`one_two_three`).

**What is counted matters.** If a single theory may use a conditional expression containing the local rules and router, it can reproduce the entire library as one composite rule (`bundle`). All the information needed to encode the rules and router must still be paid for. Neither binary branching nor the observation table fixes a language-independent number of foundational axiom systems.

### Is it all in the data?

Even a complete observed record can leave the prediction for an unobserved input open. For any missing input, two total Boolean graphs agree on every observation and disagree on that input (`unobserved`). For a nonempty all-negative sample, one completion needs one constant answer and another needs two (`same_record`). The observations, the family of allowed descriptions and the question or error criterion play distinct roles. This does not require two independent logics. A graph of everything observed is a possible record. Predicting unobserved entries requires an additional constraint, assumption or measurement.

## When is a second rule worth its cost?

The last experiment makes the cost of dispatch explicit. This is a constructed finite example. It tests a statement about compression, with no empirical inference about physics. For the observational comparison see [Quantum matter and gravity](../across_physics/expansion/README.md).

Fifteen public addresses fall into four cells defined by two successive binary tests. Cell sizes are 4, 4, 4, 3. Their respective target letters are A, A, B, C from a four-letter alphabet. Try all prunings of that tree, every leaf assignment and any subset of literal corrections. The alternative is an uncompressed table.

- One bit selects raw or tree. Raw needs 30 more bits. Tree nodes carry one split flag and leaves carry two more bits for a default letter. With k leaves there are 2k − 1 nodes, so the whole header is 4k bits.
- Each address has a one-bit flag. Overriding its prediction costs two additional bits. With m mistaken defaults and at most e mistakes allowed, the exact minimum is 4k + 15 + 2 max(0, m − e). Lean proves a lower bound for all repairs and constructs an attaining repair in `exact_price`.
- The best default mistake counts for one through four leaves are 7, 3, 0, 0. The second leaf removes four mistakes. The third removes three. The fourth removes none. The next leaf costs four header bits and pays only when it saves more than four bits in corrections. Two avoided corrections give a tie.

| Allowed mistakes out of 15 | Cheapest leaf counts | Minimum bits |
|---|---|---|
| 0 | 3 | 27 |
| 1 | 2 or 3 | 27 |
| 2–4 | 2 | 25, 23, 23 |
| 5 | 1 or 2 | 23 |
| 6 | 1 | 21 |
| 7–15 | 1 | 19 |

`frontier` proves the optimal counts at every natural-number tolerance in this grammar. Each leaf supplies a local default. A single program interprets the entire tree within one logical foundation. The raw alternative never wins.

**Changing the description language changes the answer at zero error.** In the given address order the targets consist of three runs of lengths 8, 4 and 3. Keep the tree prefix 1, move raw to 00 and add runs under 01. A four-bit length and a two-bit letter per run give an exact 20-bit code, shorter than every tree. Lean decodes this particular packet and proves the strict inequality in `shorter_presentation`. No optimality over arbitrary languages is claimed. Order and format are shared inputs, and the implementation cost of each decoder is outside this comparison.

## Reproduce the checks

Run from this directory with Lean 4.16.0 and Python 3 on the path. No Mathlib, packages, network, random seeds or training data are needed.

```bash
nohup bash verify.sh >check.log 2>&1
```

[verify.sh](verify.sh) builds fresh modules in a temporary directory and runs [Audit.lean](Audit.lean). All 41 named theorems pass. Only propositional extensionality and quotient soundness appear in the dependency lists. There is no use of Classical.choice, proof placeholders, native decision shortcuts or added axioms.

[check.py](check.py) independently enumerates 494 nonconstant binary questions for 2–8 states, all full-state decoders and all Boolean targets. It checks the headers of [404 labelled trees](plans.tsv) for prefix collisions and round-trips 6,464 tree packets, a raw table and the alternative run code. It checks every row of [prices.tsv](prices.tsv). The Lean proof handles all choices of correction positions in the cost model. The independent implementation constructs a cheapest packet for each plan and tolerance. A general bit-parser correctness theorem is outside this proof.

## Open question

- **Goal** — Decide whether two specific scientific languages cover all tasks of interest more economically than any allowed single language.
- **Where I stopped** — Unrestricted composition can absorb dispatch into one description. The tree theorem fixes a grammar and compares its local defaults.
- **Clues toward a solution** — A missing distinction can require another observation. If the information is available, a second rule helps only when its savings justify routing and model costs.
- **Likely unlock** — Fix the permissible operations, the cost of composing them, the independent evaluation questions and the tolerated errors before seeing results.
- **Smallest discriminating experiment** — Freeze two local interpreters and one composite competitor with equally priced primitives. Test on held-out cases needing both regimes. Charge the router, any side information, exceptions and the shared decoder once. Recheck the ranking under a second defensible code.
