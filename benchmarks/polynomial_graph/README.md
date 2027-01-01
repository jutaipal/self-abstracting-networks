# What should a mathematical primitive cost?

[Trained neural networks](../neural_graph/README.md) extend reversible conversion to lossless float32 archives and nested signed arithmetic for ternary ReLU models.

**Follow-up.** [Reversible nested graph conversion and subgraph analysis](hierarchy/README.md) adds paid two-input operations that can call earlier ones. The results below describe the original single-definition experiment.

[Three-page brief](Polynomial_graphs.pdf) · [Original protocol](PROTOCOL.md) · [Compiler](../../san/hasa/polynomial_graph.py) · [Graph library](../../san/hasa/polynomial_library.py) · [H-ASA worker](../../san/hasa/polynomial_worker.py)

**Charge once for a definition the receiver needs. Charge every call and its wiring.** If the reader already has the same library, report the conditional price and name the library. To compare the expressive cost of two languages, lower both to a shared basis or transmit both sets of missing definitions. A constant surcharge cannot represent this difference. An identical constant on every candidate cannot even change the winner.

## What is implemented

This branch adds an optional polynomial writer in the existing H-ASA Tier 2A slot. Input can be a sparse rational polynomial, an existing polynomial `FiniteMathGraph`, or exact values on an integer tensor grid. The output runs in SAN's existing graph evaluator. The writer can discover a variable split and a repeated unary subgraph, pay to define it, then expand calls on readback. The existing default projector, session and confirmation rules stay in place.

```python
from san.hasa import compile_polynomial, decode_written, expand_polynomial

p = {(1, 0): 3, (1, 1): 15}  # 3x + 15xy
r = compile_polynomial(p, language="learn", graph_weight=1, math_weight=1,
                       temperature=3, max_bits=80)
assert expand_polynomial(decode_written(r.code, r.language)) == p
print(r.graph.to_math_expression(), r.chosen, r.expected_graph_bits)
```

For H-ASA, give the worker the grid shape before it sees labels. The example includes only the four training values. Screen and confirmation inputs are separate.

```python
import numpy as np
from san.hasa import HASAOrchestrator, MissionSpec, PolynomialGraphWorker

worker = PolynomialGraphWorker((2, 2), graph_weight=1, math_weight=1, temperature=3)
rng = np.random.default_rng(721)
S, C = rng.uniform(-1, 1, (64, 2)), rng.uniform(-2, 2, (128, 2))
def f(x):
    return x[:, 0] * (3 + 15*x[:, 1])

h = HASAOrchestrator(MissionSpec("price", "write a polynomial graph"),
    asa_worker=worker, X_train=[[0,0],[0,1],[1,0],[1,1]], y_train=[0,0,3,18],
    X_screen=S, y_screen=f(S), X_confirm=C, y_confirm=f(C))
report = h.run(max_cycles=1)
print(report.champion_name, worker.last_compilation.chosen)
```

The worker accepts exactly representable integer observations of magnitude below 2^53 on the complete declared grid. It uses no screening or confirmation labels to write programs. A candidate is frozen before prediction. The normal gate charges all transmitted bits and keeps its own search tax. `worker.last_compilation` is a proposal. Check the gate for acceptance. The worker takes the symbolic slot for this mission and does not attach a SANSession. Use the ordinary worker for the session-specific visionary adviser. No existing predictors were migrated.

## Three different questions

1. **What split is possible?** Fix a partition A|B of active variables. Write the coefficient of each monomial as a matrix entry C[u,v], with exponents on A indexing rows and those on B indexing columns. The smallest number of products in an exact sum of functions p_i(A) q_i(B), with polynomial factors over the rationals, equals rank(C). Each product gives an outer product of coefficient vectors, so k products imply rank at most k. Conversely take a nonzero pivot C[i,j] and subtract C[:,j] C[i,:] / C[i,j]. Permuting the pivot to the corner and eliminating its row and column shows that the remainder has rank exactly one less. Repeating gives the matching construction. This proves a minimum in one grammar. It does not count the axioms of a field or the fewest gates in an arbitrary circuit.
2. **What is worth keeping?** Try every prefix of elimination with an exact residual, full elimination, direct evaluation and Horner programs with common subexpressions. Compare complete codewords. The method does not need to transmit a split index because the emitted instructions already determine the computation. It explores one pivot order per cut. The compactness guarantee is relative to the generated candidates. On the unit box each monomial has absolute value at most one. Thus a residual with coefficient absolute sum at most e may be omitted under that tolerance. The compiler recomputes this bound from the decoded graph. At e = 0 equality holds over the rationals everywhere. For e > 0 the certificate covers only the stated box, in exact arithmetic. An omitted term x³y³/1024 reaches 64/1024 at (2,2).
3. **How much prior knowledge is supplied?** For an inline program of length I and a caller of length C including the selector, a new body D is worthwhile exactly when D + C < I, counting matching headers on both sides. Reuse can pay D over several calls. For a preinstalled body the conditional cost is C. The difference D is context specific. Marginal costs can change with pointer widths and other sharing. The practical choice is to compare fully encoded programs.

### Continuous search and a discrete answer

G counts headers, variable indices, operands and output addresses. M counts operation symbols and signed rational literals. Definitions are partitioned the same way. G and M are a disjoint accounting convention within the language. They are not independent descriptions of the same function. Their sum is the exact length. The writer filters on actual `max_bits`, then prices each admissible option by S = w_g G + w_m M. Equal unit prices minimise actual bits. Arbitrary prices are preferences, with no automatic Kraft guarantee. Use the original length for coding and evidence.

At positive temperature T, distinct codewords get probabilities proportional to 2^(-S/T). This minimises expected search price minus T times entropy in bits, since the difference from the minimum is T times the KL divergence to this distribution in bits. Differentiating the finite sum gives

$$
\frac{\partial E[G]}{\partial w_g} = -\frac{\ln 2}{T}\operatorname{Var}(G).
$$

The mean can move continuously. A single best graph switches discretely and can stay fixed for a wide range of prices. For a fixed catalogue the slope is zero precisely when the graph cost is constant on the support. The tests compare this derivative with finite differences. The default returns the minimum score even when the distribution is requested. Provide `sample_seed` at T > 0 to draw a reproducible executable graph. Scores are conditional on the enumerated catalogue. The distribution is over programs, not independent evidence for a scientific explanation.

### Exact code and assumptions

The [codec](../../san/hasa/polynomial_codec.py) starts with Elias gamma codes for positive input count and instruction count. Each instruction uses a three-bit opcode in order var, const, scale, square, add, mul, then call only inside a caller. Every operand indexes earlier nodes using ceil(log2 i) bits with i previous nodes, including zero bits when there is exactly one choice. Variable IDs and the output use the same rule on their respective alphabets. A reduced p/q uses sign, gamma(|p|+1) and gamma(q). The counts and arities determine the end of the program. Invalid references, truncation and trailing bits are rejected. Search traces, compiler software, the shared decoder, grid design and dates are external to the function code.

- `native` uses the six original polynomial instructions. This is the standalone compiler default.
- `core` and `learn` use a common encoding with a one-bit flag. Zero precedes the inline graph. One precedes a unary definition followed by the calling graph. Scale becomes multiplication by a constant and square becomes multiplication by the same input twice. Both paths share identical nodes.
- `learn` also tries each repeated single-variable expression with the port name abstracted, including any constants in the definition. The body uses no calls. Multiplication and addition allow operand exchange. Distinct ports cannot become a single port. The worker defaults to this mode. It expands the stored body for execution. A shorter file may cost just as much to run.

The grid reader uses successive finite differences in a binomial basis and expands to powers. Univariate interpolation is unique below the number of distinct nodes, by the root bound. Applying that argument in each coordinate gives uniqueness for the tensor degree envelope. Outside it, x and x + x(x−1)(x−2) agree on 0, 1, 2 yet give 3 and 9 at 3. No experiment here identifies the degree envelope or learns a noise model.

## Results and controls

The [frozen comparison](benchmark.py) used seeds 70101 through 70108, four inputs, degree at most two per input, 81 observations and 128 further evaluations per problem. Primary comparison in native code used 50,110 baseline bits versus 39,971 with splits, 21 strict improvements and 19 ties. Direct monomials alone used 129,433. The baseline tried all 24 Horner orders when all four inputs were active, with and without rational content extraction. The extra split search receives more computation. Retaining the best baseline makes non-worsening by construction. Strict wins and their size are the informative measures.

The following **secondary audit** uses the common basis requested after the protocol. Both the baseline and the split search have the same available elementary operations. The last column also permits a paid unary definition within each graph. Each entry sums eight cases. The portfolio can always keep the baseline.

| Family | Ordinary search, core | With splits, core | With splits and a definition | Strict split wins in core |
|---|---:|---:|---:|---:|
| One product | 4,520 | 4,291 | 4,291 | 7 |
| Sum of two products | 19,773 | 10,487 | 10,479 | 8 |
| One changed coefficient | 5,537 | 5,036 | 5,030 | 5 |
| Within-table permutation | 20,190 | 20,190 | 20,190 | 0 |
| Sparse control | 1,315 | 1,315 | 1,311 | 0 |
| **Total** | **51,335** | **41,319** | **41,301** | **20** |

- **Interpretation.** The common-basis split search saved 19.51%. Four programs paid for a definition, saving only 18 further bits (0.044%). The changed-coefficient family used intermediate residuals but allowing them saved zero additional native bits over the portfolio retaining full elimination. Partial elimination is an option, with no demonstrated added benefit here.
- **Reuse stress test.** In a separate example summing f(x_i) for f(x) = x⁷ + 5x⁴ + 3x², two occurrences cost 165 inline versus 85 definition + 35 caller. Six cost 590 versus 230. Changing coefficients independently by position reduced the six-input saving to 28 bits. The 11-bit shared body then represents a smaller common calculation. This diagnostic fixes one order and disables splitting. Its conditional free-body comparison assumes the receiver knows the particular body in advance.
- **Weight diagnostic.** The hand-selected crossover for 3x + 15xy has (G,M) pairs (36,38) and (30,39), tying at w_g/w_m = 1/6. At ratio 1/8 the first costs 42.5 search units but is charged 74 bits. At ratio 1 the other costs 69 bits. On the four-point grid, 64 independent screen, 128 confirmation and 256 extrapolation inputs, all ten price settings recover the same polynomial. The largest absolute test error was 5.69 × 10^−14 or less. The normal H-ASA gate rejected all eleven distinct wrong reassignments of training labels at unit prices. These reassignments preserve the observed label counts. This is an illustrative falsification, not an error-rate estimate. Repeated price settings share one dataset.
- **Resource and verification costs.** Native median compilation was 104 ms without splits and 302 ms with them. Median execution on 4,096 rows was 0.783 and 0.834 ms respectively, with 16 faster selected graphs. The timing batch tiles the 128 checks, adding no independent tests. Peak process RSS was 47,364 KiB, shared across methods. Every best-per-method decoded polynomial equalled its input. Worst selected native float64 absolute error was 3.73 × 10^−9 or less. The extra audit checked 1,445 inline or definition variants of winning core graphs. A draft failure on mixed ports was blocked and corrected before the final runs, see [PG-01](../../BUGS.md).
- **Limitations.** These synthetic cases share generating templates. No model or threshold was trained on this panel. There is no claim about new distributions or biological data. The main portfolio was designed to contain these sorts of factors. No count here estimates the optimal number of axiomatic systems. The proof is algebraic, with executable checks and no Lean certification.

## Frontier and next discriminating test

**Goal.** Learn useful graph primitives across tasks with different inputs. **Where this stops.** At most one nonrecursive unary definition per graph, at most six active inputs, 256 terms, degree 64 and 256 cells per cut. No noisy or incomplete screens. **Clues.** Deliberate recurrence pays, yet mixed examples seldom share a profitable unary body. **Likely unlock.** Search multiport bodies with explicit binding equality. Freeze the library before new tasks and account for its transmission once over the whole sequence. **Smallest test.** Hold out entire source families, compare shared, shuffled and empty libraries at matched search time, and report the first task count at which cumulative savings repay the definitions. The current pilot cannot establish that transfer.

Related work includes [Kuipers, Ueda and Vermaseren on Horner schemes and common subexpressions](https://arxiv.org/abs/1310.7007) and [Hamm and Huang on matrix skeletons](https://arxiv.org/abs/1903.09698). Related SAN experiments include [recursive graph promotion](https://github.com/jutaipal/self-abstracting-networks/tree/b9e65e5ff500745857394f112adbe0b8efddd69a/benchmarks/self_abstracting_graph_language), [finite program synthesis](https://github.com/jutaipal/self-abstracting-networks/blob/357766bc3439126253da78ad32c8b9105218819c/benchmarks/granularity_abstraction/GRAPH_PROGRAM_SYNTHESIS.md) and [compression versus closure](https://github.com/jutaipal/self-abstracting-networks/blob/38862f1892ae13bd8088bf4d415f58c1aee10e39/adversarial_self_abstractor/proofs/finite_projection/OPTIMAL_OR_SOLVED.md).

## Reproduction

From repository root on `math-graph-rank-splits`. Python 3.12.16, NumPy 2.3.5, Linux x86-64 CPU. Optional ReportLab for the brief. The original code, raw panel, weights and additional checks are at `21f9b5f0`, `0847a9e0`, `bfd340e7` and `4d537864`. Seeds and complete programs are in [native records](raw.json.gz), [common records](common.json.gz) and [worker records](fluid.json), with [resource counters](resources.json). Same-seed repeats matched byte for byte excluding timing metadata. Fifteen new tests and twelve existing universal projector tests passed.

```bash
nohup bash -euo pipefail -c '
export OPENBLAS_NUM_THREADS=1
b=benchmarks/polynomial_graph
d=$(mktemp -d)
python3 -m unittest discover -s tests -p "test_polynomial*.py" -v
python3 -m benchmarks.polynomial_graph.benchmark "$d/native.json" "$d/resources.json"
gzip -dc "$b/raw.json.gz" | cmp - "$d/native.json"
python3 -m benchmarks.polynomial_graph.audit_language "$d/common.json"
gzip -dc "$b/common.json.gz" | cmp - "$d/common.json"
python3 -m benchmarks.polynomial_graph.fluid "$d/fluid.json"
cmp "$b/fluid.json" "$d/fluid.json"
echo "Verified records in $d"
' >polynomial_graph.log 2>&1 &
```
