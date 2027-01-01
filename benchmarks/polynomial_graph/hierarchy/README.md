# Converting a graph back and forth

**An existing graph can now become a small library, and the library can be expanded back into ordinary SAN nodes.** The earlier writer selected among equivalent polynomial programs and could define one unary operation. The new opt-in path accepts an existing arithmetic graph, searches for repeated one- or two-input calculations, and lets later definitions call earlier ones. It does not require expanding the whole graph into polynomial coefficients.

[Protocol](PROTOCOL.md) · [Implementation](../../../san/hasa/polynomial_hierarchy.py) · [Tests](../../../tests/test_polynomial_hierarchy.py) · [Programs and bindings](results.json.gz) · [Timings](times.json)

## Try it

```python
from san.hasa import analyse_subgraphs, compile_polynomial, decode_hierarchy
from benchmarks.polynomial_graph.hierarchy.cases import example

g = example(72101, "nested")  # a flat SAN DAG without named operations
catalogue = analyse_subgraphs(g)
for price in (1, 4, 16, 4, 1):
    form, executable = catalogue.convert(definition_weight=price)
    print(price, form.bits, form.depth, form.body_bits)
print(form.inspect())          # definitions first, caller last
assert decode_hierarchy(form.code).nodes == catalogue.source.nodes

# Analyse only the multiplication at original node 6, treating its inputs
# as independent local variables in this order.
part = analyse_subgraphs(g, root=6, ports=(0, 1))
print(part.source.to_math_expression())
```

Without explicit ports, the selected cone retains the graph's original input coordinates. Explicit ports cut every path to a variable. They can include non-polynomial nodes because their outputs become external inputs to the selected calculation. The writer certifies the local map given the boundary values. It makes no claim about how those boundary values were obtained. In the inspection listing an instruction is (operation, local input IDs, variable or earlier definition ID, literal). The sites field records the matched parent roots and ordered bindings at each extraction step. Parent IDs refer to that step's working graph, not the original input IDs.

For an exact coefficient table, use `compile_polynomial(p, language="hierarchy", max_definitions=2)`. It first writes a native arithmetic graph at neutral prices. For exact grid observations, set `PolynomialGraphWorker(shape, language="hierarchy", graph_weight=1, math_weight=1, definition_weight=1)` in H-ASA's symbolic slot. The standard worker retains its existing language by default. The new worker path uses the same gate and charges the entire selected code. The analytic identity check applies to the compiler's arithmetic graph. The inference from observations remains conditional on the degree envelope in the [parent note](../README.md).

## What the weights change

The two original weights price wiring G and operator/literal bits M. A third, optional weight d multiplies both prices inside definitions. The dictionary count stays with the caller. With fixed candidate set and budget the score is

$$
S = w_g G_c + w_m M_c + d(w_g G_b + w_m M_b).
$$

At all ones this is the transmitted length. Lowering d favours assigning work to reusable definitions. At d = 0 the bodies are effectively free for search. All bits still count against the hard cap and in confirmation. With fixed wiring and operator prices the optimal weighted body cost is nonincreasing in d. To see this, write the optimality inequalities for two prices d1 < d2 and add them to get (d2 - d1)(B2 - B1) ≤ 0, where B is weighted body cost. The number of definitions need not be monotone. On the same finite catalogue the deterministic tie rule makes a return to any previous price exactly reversible. These claims concern selection, not global minimality.

For the example above, a sweep at d = 1, 4, 16, 4, 1 gave **290, 380, 1,062, 380, 290 bits**. At neutral prices a 104-bit two-argument operation was reused three times inside a 56-bit operation. The caller used that higher operation three times plus one direct lower call. Its 127 bits and the three-bit count complete the 290-bit message. The two original prices alone did not change the winner on the nested family at the tested extremes. A separate post hoc example x³ + y³ did switch. The inline form has (G,M) = (36,21) and the reusable form has (30,24), so their crossover occurs at w_g / w_m = 1/2. Alternating 1/8 and 8 for 100 cold conversions gave exactly 57 and 54 bits, with no code or coefficient drift.

## Small constructed panel

Each row sums six seeds, 72101 through 72106. All arms use the same encoding and inventory. Flat permits two independent definitions. Nested permits one definition to call the other. Parameter changes in the second family preserve part of the common structure.

| Graph family | Inline | One definition allowed | Flat | Nested |
|---|---:|---:|---:|---:|
| Nested reuse | 6,374 | 2,282 | 2,282 | **1,742** |
| Changed coefficients | 8,370 | 6,666 | 6,666 | 6,666 |
| Flat reuse | 1,946 | 1,244 | 1,244 | 1,244 |
| No repeats | 276 | 276 | 276 | 276 |

The 23.7% extra reduction versus flat appeared only when the construction contained repeated compound operations. The additional option could never make neutral selection worse. The controls test whether it helped strictly. The six seeds vary constants and input placement within the same templates. They are not six independent discoveries of a new law. No gain in speed or out-of-family prediction follows from shorter storage. Median initial mining took 45.7 ms, 17 selections with checks took 23.0 ms, and six fresh rebuilds took 321 ms per graph on this CPU.

**Back-and-forth checks.** Every one of 1,842 codewords decoded to the identical canonical arithmetic DAG, including input order at noncommutative calls. All selected forms matched exact coefficients and float64 outputs on 128 seeded points per case. Across 24 cases, 408 selections and 144 cold rebuilds recovered the same code at the same prices. Reruns gave byte-identical records excluding timings. Canonicalisation merges identical nodes, sorts commutative operands, and expands square and scale. It preserves the arithmetic, not arbitrary source node numbers or dead instructions. The caller and definition bodies use the previous code with a three-bit call opcode, fixed-width earlier body index and explicit operands. The count k is encoded by k ones and a zero. Backward-only references ensure acyclic expansion.

**Bug PG-02.** Repeated recompilation of an already lowered graph could alternate between 69 and 65 bits, even at constant prices. Across 40 sequences (176 writes), same-price code drift fell from 11 to zero after preserving input ordering and resolving ties consistently. In the additional 60-case stress test, seed 73559 first exposed a one-time change of 175 to 171 bits after body expansion. The deterministic one-definition path now tests up to four improving passes internally. All 60 expressions were stable across five writes. See [before](legacy_before.json), [after](legacy_after.json), [stress](stress.json.gz) and [bug log](../../../BUGS.md). These checks cover deterministic conversions. A stochastic draw requires its seed and unchanged candidate distribution.

**Limits and next test.** The goal is to reuse learned programs across independent tasks. The current search stops at 256 lowered nodes, four definitions, two input ports and a limited beam (default eight, maximum 128). It tries later definitions only on the main block. A locally expensive candidate can still enable useful composition, and the finite beam may discard it. A wider search or a cost bound on future reuse could help. The smallest discriminating experiment is to learn the library on one family, freeze it, and compare cumulative transmission and execution costs on a disjoint family against flat and shuffled dictionaries.

## Replay

From the repository root at the branch head. Python 3.12.16 and NumPy 2.3.5 on Linux x86-64. The protocol is at `6becd5db`, initial conversion and failing traces at `f63315d5`, and the fix at `3c4dfbbe`. Run the legacy probe at the initial conversion commit to reproduce the pre-fix record.

```bash
nohup bash -euo pipefail -c '
export OPENBLAS_NUM_THREADS=1
b=benchmarks/polynomial_graph/hierarchy
d=$(mktemp -d)
python3 -m unittest discover -s tests -p "test_polynomial*.py"
python3 -m benchmarks.polynomial_graph.hierarchy.roundtrip "$d/results.json" "$d/times.json"
gzip -dc "$b/results.json.gz" | cmp - "$d/results.json"
python3 -m benchmarks.polynomial_graph.hierarchy.legacy "$d/legacy.json"
cmp "$b/legacy_after.json" "$d/legacy.json"
python3 -m benchmarks.polynomial_graph.hierarchy.stress "$d/stress.json"
gzip -dc "$b/stress.json.gz" | cmp - "$d/stress.json"
' >hierarchy.log 2>&1 &
```
