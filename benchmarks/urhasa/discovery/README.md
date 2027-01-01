# When can a compound expression be translated before its parts?

**At the same limit of 512 table entries per expression, checking the whole expression first yielded 1,328 correct translations versus 1,031 for bottom-up checking.** Neither certified method produced a wrong answer. With unlimited checks, both found exactly the same 1,384 answers among 5,472 nested expressions. Search order changed the work needed to find what was identifiable.

[Implementation](../../../san/hasa/urhasa/discovery.py) · [Lean theory](../theory/README.md) · [Protocol](PROTOCOL.md) · [Test cases](worlds.py) · [Evaluator](run.py) · [Combined counts](combined.json) · [Replay](replay.sh)

## Using the API

```python
from san.hasa.urhasa import UrHASA

# Complete local observations. No paired symbols or paired values.
left = [("next", (x,), y) for x, y in zip("abcd", "bcda")]
right = [("move", (x,), y) for x, y in zip("wxyz", "xyzw")][::-1]
model = UrHASA.discover(left, right)
w = model.forward
assert len(w.correspondences) == 8
assert len(w.core(1)) == 2
assert w.translate(("next", 0)).status == "ambiguous"
assert w.write(("next", ("next", 0))) == ("move", ("move", 0))
assert model.backward.write(("move", ("move", 0))) == ("next", ("next", 0))

# Inspect the ambiguity and ask for a sufficient batch of paired values.
print(w.translate(("next", 0)).witness)
batch = w.questions()
assert len(batch) == 2
answers = dict(zip("abcd", "wxyz"))  # replace with experimental responses
refined = model.observe([(x, answers[x]) for x in batch])
assert len(refined.forward.core(1)) == 4
assert w.rules["next"] is None  # the original model is still available
```

Each row is `(operation_name, ordered_inputs, output)`. The local data specify the operations. No source-to-target rule dictionary, paired operation names, known coordinate order or cross-language labels are required. The carrier is inferred from all argument and result labels on each side. Supply `left_values` and `right_values` to declare intended carriers explicitly, especially when samples could omit a value entirely. The model assumes all relevant operation names have been observed, local tables are complete and noiseless, and alignment is by bijection. Paired observations, if available, go in `anchors=[(source_value, target_value), ...]`.

* `w.core(k)` returns **every distinct common term operation of arity k**, with a source expression, a target expression and both tables. Tables are in lexicographic index order relative to `w.source_values` and `w.target_values`. A correspondence lists target labels in source order. Expressions use positional ports, as in the original writer. An arbitrary arity is requested separately. No finite list of all expressions is constructed.
* `w.translate(t)` returns a term, status, number of compound checks, table cells and an optional disagreement witness. `w.write(t)` returns just the term or raises `Untranslated`. A witness gives two surviving maps and a target input where they imply different outputs. `budget` means no decision within the check allowance. `unresolved` is the primitive-only baseline's refusal. `order="guess"` is an unsafe control.
* `w.questions(costs=None)` finds a minimum-cost batch to identify all primitive translations. Optional costs map source labels to nonnegative integers. `model.observe(...)` filters the maps and produces a new writer pair. It leaves the original evidence available. An empty family raises `Inconsistent`. There is no automatic licence to infer meanings from contradictory pairs.
* Existing `UrHASA.fit` remains available for prealigned models. This opt-in API implements the finite case of the [maximal common language theorem](../theory/Core.lean). The Lean proofs concern the mathematical model. The Python code has separate executable tests.

## Derivation from observations

1. Build each local operation table independently, rejecting contradictory, incomplete or non-functional rows. For a requested arity, start with projections and compose local operations to a fixed point. Each distinct table has a finite minimum-depth witness. At each round consider argument tuples involving a newly reached table. Every finite term is therefore covered by induction on depth.
2. Enumerate all bijections respecting given pairs. Keep a mapping only if every transported primitive is definable in the other language in **both** directions. Only primitive arities are needed to infer the mappings. No three-input test operations participate in that inference.
3. For a source operation, transport its complete table under every surviving mapping. Agreement gives one target table, and therefore a target witness. Disagreement supplies a counterexample. This is maximal under the stated assumptions because any single correct target program would have to realize each of those transported tables simultaneously. All possible mappings must be retained, even ones leading to longer programs.
4. To select paired-value experiments, compare a reference mapping with each mapping inducing a different writer. Find the cheapest subset of points hitting every resulting difference set. The [path theorem](../theory/Experiments.lean) justifies using one reference for this unfiltered family. The check independently compares possible batches by size on every fixture.

The symmetry group is **never given to the learner**. The independent scorer uses known cyclic and affine symmetries to check the inferred set for equality. It also checks the source and target expressions of every common table against independently generated operation families. These checks run after fitting. The compiler can enumerate the exact common language despite not knowing the true correspondence.

| Input language pair | Arity shown | Possible mappings before anchors | Common / all operations | After one pair | Minimum pairs to identify all rules |
|---|---:|---:|---:|---:|---:|
| Four-state cycles | 1 | 8 | 2/4 | 2/4 | 2 |
| Six-state cycles | 1 | 12 | 2/6 | 2/6 | 2 |
| Eight-state cycles | 1 | 32 | 2/8 | 2/8 | 2 |
| Addition vs subtraction with shifts modulo three | 3 | 6 | 9/81 | 27/81 | 2 |
| NAND vs NOR | 3 | 2 | 16/256 | 256/256 | 1 |

The cycle operations are identity and a half-turn. Boolean operations must be unchanged under simultaneous complementation of inputs and output. For an affine operation to survive all relabellings modulo three, its constant must vanish and its coefficients sum to one. These analytical tests were confined to the evaluator.

## Did the order help?

The solver sees separate, randomly labelled one-step tables. The test generator uses no acceptance filter based on outcomes. Test syntax is generated after fitting, with different streams for each direction, seed and family. Three-input trees must use all three ports, so they are unseen as ternary operations during fitting. Shared operations and local values are intentional. Target catalogues are prepared from local semantics irrespective of queries, with setup timed separately. The task measures translation of new syntax over known finite algebras. It does not measure extrapolation from missing local measurements.

The primitive-only method refuses a tree if a required rule is ambiguous. Both compound methods first take the same direct path if every primitive is identified. Otherwise the whole-first method checks the root. The bottom-up method visits children first but can still certify a parent after a child fails. Both can use one, four or unlimited compound checks. They share local catalogues and within-expression table memoisation. One root check is sufficient in this model because it evaluates every possible input and compares all surviving interpretations until disagreement. Counting checks alone strongly favours this order.

| Evidence | Trees | Primitive only | Bottom-up, four checks | Whole first, one check | Bottom-up, unlimited | Whole first, unlimited |
|---|---:|---:|---:|---:|---:|---:|
| No pairs | 5,472 | 0 | 245 | 1,384 | 1,384 | 1,384 |
| One pair | 5,472 | 1,155 | 1,445 | 2,624 | 2,624 | 2,624 |
| Minimum identifying batch | 5,472 | 5,472 | 5,472 | 5,472 | 5,472 | 5,472 |

Each cell counts correct translations. Every unanswered expression in the unlimited whole-first arm had a checked pair of conflicting interpretations. Without paired observations, guessing the first surviving mapping produced 2,813 correct and **2,659 incorrect** answers. The certified writer abstained on all 4,088 ambiguous cases. A compatible but deliberately wrong full value pairing produced 3,803 errors when judged against the true convention. External grounding matters even after an internally consistent fit. Non-injective or contradictory anchors were rejected. A cyclic permutation of the output labels invalidated every certified answer.

### Equal table-work ceilings

The following counts come from the recorded full executions without anchors. A result counts only when it fits the stated ceiling. This offline comparison avoids treating a root check as equal in cost to a small subterm check. Each cell is one evaluated primitive output or one transported table entry for a candidate mapping. Syntax traversal, direct substitution, lookup, preprocessing and emitted program length are excluded. This is a work proxy, not a hard wall-time bound or an optimized anytime scheduler.

| Depths | Trees | Whole at 512 | Bottom at 512 | Both unlimited | Whole cells, unlimited | Bottom cells, unlimited |
|---|---:|---:|---:|---:|---:|---:|
| 4, 6, 8 | 2,592 | 1,019 | 779 | 1,036 | 461,370 | 1,225,404 |
| 5, 7, 9 | 2,880 | 309 | 252 | 348 | 488,839 | 1,576,102 |
| Combined | 5,472 | 1,328 | 1,031 | 1,384 | 950,209 | 2,801,506 |

With one anchor and a 128-cell ceiling, bottom-up alone solved seven trees across the two panels. Some partial translations can compose without rechecking the full table. The aggregate advantage for root-first search is conditional on this workload. Once the mapping is identified both orders use the same primitive path. A bottom-up evaluator that defers uncertainty checks until the root implements the same certification order as the whole-first method.

### What the counts mean

The initial even-depth pilot used seeds 84011–84013. It favours the four-cycle and excludes the six-cycle half-turn. We preserved that result and committed a [follow-up](PROTOCOL.md#follow-up-after-the-even-depth-run) before running odd depths with seeds 84501–84503. Without anchors, odd-depth four- and eight-cycle cases yielded **zero** translations. All 189 identifiable six-cycle cases in that panel were half-turns. In the initial panel the 174 identifiable six-cycle cases were identities. All panels ran in both directions.

The 1,384 certain translations comprise 687 projections and 697 other expressions. Of the latter, 122 depend on at least two inputs. Deduplicating by family and full native truth table gives 300 distinct operations in the test trees, of which **28** were identifiable, including **13** depending on at least two inputs. The 28 are a subset of the 31 identifiable family/operation combinations in the exhaustive catalogues above. Trees and seeds share algebras, and syntax can recur across seeds. These are descriptive counts, without independent-sample significance claims.

## Limits and reproduction

The current solver enumerates bijections and saturates finite term tables. The default limits are 50,000 candidate permutations and, per local arity, 100,000 operation applications and five million application output cells. The existing table helper caps a table at 65,536 rows. A failed limit raises an exception rather than reporting a partial language as maximal. These are separate from the compound-check allowance. Expanded output trees may be large. The native scorer reuses shared nodes while separately counting expanded operations. Larger carriers, incomplete operation tables, noisy data, and biological or neural prediction are untested. No default H-ASA orchestration path changed.

[Even-depth summary](results/summary.tsv) · [Odd-depth summary](odd/summary.tsv) · [Even work](results/work.tsv) · [Odd work](odd/work.tsv) · [Even timings](results/resources.json) · [Odd timings](odd/resources.json)

The compressed JSON for each seed stores observations, hidden labels for audit, query sets, local closure sizes, inferred operation pairs and cases. Each case contains depth, source expression, source size, expected table, class, identifiability, errors under false grounding and all arm outcomes. An outcome contains status, wrong rows, expanded output operations, compound checks, table cells and wrong rows under the output permutation. A missing answer uses null for errors and size. Reconstruct the emitted term with the saved input and the arm settings in [run.py](run.py). Resources are single-process timings. The two original runs took 16.3 and 21.9 seconds, with peak RSS below 51 MiB. Verification and evaluation are included. The test suite uses Python 3.12.16 and NumPy 2.3.5.

From the repository root run

```bash
nohup bash benchmarks/urhasa/discovery/replay.sh > discovery.log 2>&1 &
```

The script runs the 56 focused checks and compares the deterministic outputs of both panels in a fresh directory. Timing measurements are excluded from byte comparisons.

**Goal.** Keep exact certainty on larger carriers. **Where this stops.** Enumerating every permutation and every local term table grows too quickly. **Clue.** A single contradictory pair suffices for rejection, and many mappings act identically on whole sublanguages. **Likely unlock.** Represent remaining symmetries with group generators and cache counterexamples across terms. **Smallest discriminating experiment.** Compare against this exhaustive oracle on the same families, then hide two independent cycles in one carrier and test errors on expressions mixing their coordinates.
