# urHASA learns a translator and revises its own vocabulary

[Implementation](../../san/hasa/urhasa) · [Tests](../../tests/test_urhasa.py) · [Pilot protocol](PROTOCOL.md) · [Raw outputs](results)

A writer has one executable target expression per source operation. urHASA learns these expressions in both directions, looks for repeated structure **inside its own rules**, and pays to turn useful structure into new operations. The next search can call those operations. An earlier writer remains available even if a later vocabulary transfers poorly.

On the binary Boolean development example it invented `N(x,x)` while writing in NAND. Its initial 207-bit writer covered 15 of 16 functions. Factoring that one definition reduced the same writer to 189 bits. Searching again with the new operation yielded a **185-bit writer covering all 16**. Search took 84 candidate applications initially and 205 cumulatively. Compression and the cost of finding a program are different measurements.

## Use a pair of languages

For missing or contradictory measurements, [UrHASA.noisy](noise/README.md) derives the uniformly translatable expressions and selects the next experiment under a hard budget and permitted translation error.

For unaligned finite data, see [UrHASA.discover](discovery/README.md). It identifies common operations and selects an exact batch of paired-value queries. The examples below use the original aligned writer.

```python
from san.hasa.urhasa import Language, Op, UrHASA, Writer

logic = Language.finite("logic", (0, 1), [
    Op("not", 1, lambda x: 1 - x),
    Op("and", 2, min),
    Op("or", 2, max),
    Op("xor", 2, lambda x, y: x ^ y),
])
nand = Language.finite("nand", ("F", "T"), [
    Op("N", 2, lambda x, y: "F" if x == y == "T" else "T")
])
pair = UrHASA.fit(logic, nand, max_ops=6, rounds=4).require_total()
expr = ("xor", ("and", 0, 1), 2)
other = pair.forward.write(expr)
back = pair.backward.write(other)
assert logic.evaluate(expr, 1, 1, 0) == nand.evaluate(other, 1, 1, 0)
assert logic.evaluate(back, 1, 1, 0) == 1
frozen = Writer.decode(pair.forward.encode(), logic, nand)
assert frozen.write(expr) == other
```

Integers denote input ports. A tuple starts with an operation name and contains its children. A nullary operation is a one-element tuple. The order of the two finite carriers specifies how values correspond. Native callbacks see native values. `evaluate` takes and returns aligned zero-based indices for finite languages. Native names can differ completely. Define every operation on the whole carrier. Support is single-sorted with arities 0–8 and at most 65,536 rows per finite table.

Supply **operations and their semantics**, without pairwise translation templates. For example, one language can have implication and negation and another can have truncated sum, negation, minimum and maximum. For formal algebras give `symbols(n)` returning free generators whose canonical values are hashable and whose equality is stable under substitution. This is a mathematical obligation on the adapter. Floating-point probes or sampled assignments cannot certify it. The supplied [rational polynomial adapter](../../san/hasa/urhasa/arithmetic.py) uses exact sparse monomial coefficients.

A one-way writer is available through `learn(source, target, ...)`. Search can be partial. Inspect `writer.missing` and `writer.history`, or call `pair.require_total()` to require both translations. An unknown source operation raises an error and a missing rule raises `Untranslated`. Failure to find a term within the caps leaves expressibility open. Meet-only terms are monotone, so no composition can implement Boolean negation. More generally a pair of arbitrary axiomatic systems need not have equivalent observations or mutually definable operations. urHASA does not infer that correspondence from prose.

## Round trip with the H-ASA writer

```python
from san.hasa import compile_polynomial
from san.hasa.urhasa import UrHASA
from san.hasa.urhasa.arithmetic import ARITHMETIC, POLAR, generators, graph_round_trip

pair = UrHASA.fit(ARITHMETIC, POLAR, symbols=generators,
                  max_ops=5, budget=60000).require_total()
source = compile_polynomial({(1, 0): 3, (1, 1): 15})
polar, restored = graph_round_trip(source.graph, pair)
assert restored.code == source.code
print(pair.forward.rules["mul"])
```

The search found \(xy=((x+y)/2)^2-((x-y)/2)^2\). The polar vocabulary supplied squares, midpoints, half-differences and subtraction. The identity was absent from the search code. The graph interface binds rational constants as extra ports. `BoundTerm.from_graph` also accepts a polynomial worker's graph. `graph_round_trip` checks coefficients on the raw return and calls H-ASA's existing polynomial compiler to consolidate the result, then checks again. The check is coefficient equality. Reproducing identical code depends on the original writer and prices. The interface only accepts the existing rational polynomial DAG fragment. Large tree expansions can exceed the declared limit.

## How the outer loop works

1. Tabulate each source operation on all assignments, or evaluate it once on free generators. In each arity, start from projections and enumerate target terms by increasing number of operator applications. Merge equal semantics. Count one attempt per candidate operation with arguments, including duplicates. The cap applies cumulatively across arities and passes in one direction. Tabulation, pattern mining, code pricing, replay and macro evaluation costs are outside this counter. A cap on attempts gives no CPU-time guarantee.
2. Mine repeated subexpressions at cuts of depth 1, 2, 3 and entire subtrees. Replace bound arguments with positional holes in first-occurrence order. Repeated holes require exactly equal subterms. Keep the greedy edit saving the most bits across the entire current rule table, with strictly positive savings. Definitions can call earlier definitions. Replay every incumbent after each fold. A subsequent search may increase total bits by acquiring new rules. `folded_bits` records the same-coverage comparison.
3. Re-enter synthesis with the learned definitions as executable target primitives. Retain all previously covered operations. Replace an incumbent rule only with a shorter checked equivalent. The emitted target expression expands definitions by default. `compact=True` retains dictionary calls and therefore depends on the writer. The procedure abstracts the compiler's rule bodies, leaving the search algorithm and equivalence checker fixed. No H-ASA defaults or SemanticComposer behaviours changed.
4. Inspect `writer.rewind(i)` to recover a stage. Use `selected, scores = writer.select(validation, max_ops=3, budget=1200)` on independent tasks and `selected.transfer(test, max_ops=3, budget=1200)` to compile new operations with that dictionary frozen. Validation spends up to the given budget **per stage**. The ranking minimises missing rules, then transmitted bits, then stage index. For a coverage floor use `selected.guarded_transfer(test, native_reserve=600, max_ops=3, budget=1200)`. This retains every native solution found using the reserve and spends remaining attempts on the learned vocabulary. The guarantee concerns the reserve alone.

**Why execution preserves meaning.** Each checked target rule agrees with its source operator on all input tuples in a finite carrier. In the polynomial adapter the rule is an identity in free indeterminates. Variables are unchanged. Assuming translated children agree, substituting their values into the parent rule gives equal outputs. Structural induction proves the result for every finite covered term within expansion limits. Applying the argument in both directions gives semantic round trips. A compact rule can be expanded by induction on its definition index. No syntax bijection or theorem about arbitrary axiom systems follows.

**Code accounting.** The receiver knows both ordered signatures and the decoder. Encode the definition count plus one with Elias gamma. Each definition transmits gamma of arity plus one and its prefix tree. Each source slot transmits a presence bit and, if present, a prefix tree. A port uses `0` and a fixed-width index within its arity, a native op uses `10` and a fixed-width target index, and a call uses `11` and gamma of its one-based definition ID. Arity determines the number of children. Fixed-width indices take zero bits for singleton alphabets. The decoder checks earlier-only references, complete consumption and semantic replay. Conditional writer bits exclude supplied semantics, the alphabet, search traces and the separate data graphs. Search minimises operator count within the visited candidates, with first-witness ties. It does not minimise code length globally.

## What transferred

The [protocol](PROTOCOL.md) was frozen at `929ebf2` after development. Each split grouped three-input Boolean truth tables by input permutation and output complement. The learner saw only discovery operations. Selection used the next orbit groups. Test **specifications** were supplied to a frozen-vocabulary synthesizer. This measures ability to express new operations under constraints. It is not a test of predicting missing truth-table entries. Totals combine overlapping partitions and two target languages. The 392 cases are dependent.

| Vocabulary | Max ops | Exact / 392 | Interaction / 380 | Rare positive / 10 | Rare negative / 10 | Attempts | Median native ops | Search seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 3 | 59 | 47 | 1 | 1 | 846 | 3 | 0.013 |
| Learned | 3 | 134 | 122 | 8 | 9 | 5,162 | 25 | 0.891 |
| Native | 12 | 200 | 188 | 5 | 5 | 7,200 | 5 | 0.179 |
| Learned at 3 | 12 | 174 | 162 | 9 | 9 | 7,200 | 13.5 | 1.021 |

Every emitted rule passed all eight valuations. Missing operations were abstentions. No incorrectly associated rule passed after deranging entire truth tables. This is a deterministic checker control. The rare subsets are small. No significance or speedup claim is warranted. Native size is conditional on successful synthesis, so the sets differ. A macro counted as one operation can expand into many native nodes. At three operations native search exhausted its grammar early. At twelve both methods spent the full attempt allowance. [Resources](results/resources.json) include discovery search times, peak process RSS (47.3 MiB on Linux) and a 9.25 s wall time for the first pilot. Timings are single-run measurements.

**Cross-checks.** All 2,056 nested binary Boolean and 540 nested three-valued input evaluations agreed through both translations. On 36 signed bilinear graphs with two passes each, all 72 exact coefficient checks and all 72 native code comparisons passed. Median native graph length grew from 84 to 537 bits on raw return and fell to 84 after recompilation. The two arithmetic writers cost 72 and 43 bits separately. No definition was retained for those short signatures. They demonstrate translation across different bases of the same rational algebra.

## Change of arity and failure analysis

The [second protocol](PROTOCOL.md#follow-up-after-the-first-pilot) at `274dc25` added 832 distinct four-input read-once functions using every input. The following cells give exact counts for a fixed native vocabulary, a vocabulary chosen at three operations, and one chosen at the current cap. The last column in each group adds a 600-attempt native reserve out of 1,200. This reserve was tested *after* observing the failure on the same tasks.

| Target and seed | Native 3 | Selected 3 | Reserved 3 | Native 12 | Fixed 12 | Selected 12 | Reserved 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NAND 7301 | 15 | 0 | 15 | 103 | 0 | 0 | 54 |
| NOR 7301 | 15 | 81 | 76 | 103 | 81 | 103 | 103 |
| NAND 7302 | 15 | 15 | 15 | 103 | 106 | 106 | 69 |
| NOR 7302 | 15 | 15 | 15 | 103 | 106 | 103 | 103 |
| NAND 7303 | 15 | 75 | 65 | 103 | 75 | 103 | 103 |
| NOR 7303 | 15 | 81 | 76 | 103 | 81 | 103 | 103 |

At twelve operations, matching the validation cap brought median coverage from 81 to 103, equal to native. On NAND 7301, three-input validation preferred a vocabulary that exhausted the budget before reaching any required four-input functions. Reserving native search prevented total failure at both caps and cost coverage elsewhere. No single schedule dominated.

## Reproduce from the branch root

```bash
nohup bash -ec '
  export OPENBLAS_NUM_THREADS=1
  python3 -m unittest discover -s tests -p "test_urhasa*.py"
  python3 -m unittest discover -s tests -p "test_polynomial*.py"
  python3 -m benchmarks.urhasa.run
  python3 -m benchmarks.urhasa.transfer4
  python3 -m benchmarks.urhasa.reserve
  python3 -m benchmarks.urhasa.summary
' > urhasa.log 2>&1 &
```

Python 3.12.16, NumPy 2.3.5, CPU. All three runs accept a separate output directory. The reserve replay reads the committed four-input choices. In the three-input JSON files, each result row stores source mask, emitted mask, deranged reference mask and expanded operator count. The split lists include abstentions by set difference. Four-input JSON contains emitted IDs and full writer codewords. Graph rows give grid labels, then start bits, raw bits, restored bits and identical-code flags. All deterministic outputs matched on a second run with different Python hash seeds. The 12 new tests, 24 polynomial regressions and 12 universal-projector checks passed. The last 12 were run directly as Python unittest function cases.

## Open questions

The [correspondence theory](theory/README.md) now resolves the noiseless bijective case with known operation tables, including the minimum cost of identifying a translator. The remaining questions concern unknown semantics, noisy observations and practical synthesis.

* **Goal.** Learn correspondences for descriptions with different carriers, partial information or genuinely incompatible assumptions.
* **Where this stops.** Carrier alignment or a common formal semantics is supplied. The writer only learns executable terms over operations in the supplied languages. Shared operations, signatures and deterministic equality are strong priors.
* **Clues.** Two descriptions can agree on every provided observation while differing on an unseen input. Multiple compatible alignments can also fit all existing pairs. The current method cannot identify a unique bridge in those settings.
* **Likely unlock.** Preserve competing alignments, ask for a discriminating observation and support explicit counterexamples and partial maps. Investigate interleaving native and abstract candidates by measured work.
* **Smallest discriminating experiment.** Hide the ordering of a small carrier with symmetries. Fit on partial correspondence pairs. Test whether a new query resolves ambiguity before permitting translation. Use fresh arities to evaluate routing.

This is an engineering pilot. Predictive benefit, including the separate raw-sequence PWM500 track, is untested. The exact checks concern the stated domains and supply no probabilistic calibration or biological performance result.

urHASA-training-loop · [One controlled experiment](grammar_one/branch/README.md) compares global and local branch permissions, one-shot transfer and the strict anonymous one-number limit.

urHASA-training-loop · [Shared composition rules](grammar_one/sharing/README.md) tests exact adaptive schedules, unlabelled subpanel induction and one-shot transfer after a reset.

urHASA-training-loop · [Incomplete three-operation evidence](grammar_one/incomplete/README.md) tests minimal additional experiments, implication discovery, the limit of extrapolation and fresh one-shot calculations.

urHASA-training-loop · [Sharing and four-operation exceptions](grammar_one/exceptions/README.md) derives four implication templates with no fully observed pairs and tests the minimum direct experiments for missing and unexpected behaviours.

urHASA-training-loop · [Paired removal tests](grammar_one/paired/README.md) recover hidden changes and missing predictions, with reset and mismatched-evidence controls.

urHASA-training-loop · [Discovering interventions](grammar_one/intervene/README.md) synthesizes unnamed button sequences, prices calibration and certifies the cost of detecting hidden changes with and without a reference.

urHASA-training-loop · [Experimental insufficiency](grammar_one/boundary/README.md) tests all 165 simultaneous panels, prices receiver access and derives a minimal historical record.
