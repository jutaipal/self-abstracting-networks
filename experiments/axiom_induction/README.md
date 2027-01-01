# Can H-ASA learn its axioms?

**The current projector selects laws inside a supplied language. A small extension can also learn sets of rules and change the language when observations refute them.** This experiment found the shortest consistent conjunctions under a finite code. It leaves open how to learn the observation language and the inference rules themselves.

[Precedents](RELATED_WORK.md) · [Frozen protocol](PROTOCOL.md) · [Axiom search](laws.json) · [Search timings](timings.json) · [Counterexamples](stress.json) · [Budget regression tests](../../tests/test_frame_budget.py)

## Where the assumptions enter

The [decimal pilot](https://github.com/jutaipal/self-abstracting-networks/tree/71f90161cd172fcfcd1195dae775e668b20aece6/experiments/decimal_geometry) supplied the polynomial and differential-equation families, the interpretation of π as a crossing time, and a way to remove drift. The curated catalog and ordinary enumeration recovered the same continuations. It demonstrated conditional consistency. A learner seeing only digits has no observation relating a coordinate to a distance. More digits of the same two scalars cannot distinguish all possible interpretations.

Three levels need separate accounting.

1. A **primitive** is an operation available to the learner. The [basis](../../san/hasa/math_graph_projector.py#L489) mixes arithmetic, trigonometry, saturation, clipping, quadratic fixed points and a two-dimensional radial norm. This is a useful engineering prior. A direct norm primitive makes a test of geometry discovery much easier.
2. A **law** is a chosen relation between observables. The [projector](../../san/hasa/math_graph_projector.py#L683) fits coefficients and structure using residual alignment and refitting. The [graph-length estimate](../../san/hasa/math_graph_projector.py#L652) charges a fixed opcode cost, a pointer allowance and rational terms. It does not transmit the implementations of these primitives, a full specification of all grids or every node parameter. Its scores should be interpreted within that implementation.
3. A **frame** assigns truth values to assumptions needed by several routes. The [_tier_assumptions function](../../san/hasa/math_graph_projector.py#L1998) sets these flags from a tier name. For example, a smooth residual requires `discrete_exact=False` and the affine route requires `discrete_exact=True`. A conflict between such flags can come from the labeling convention. The [consolidator](../../san/hasa/frame_consolidator.py#L255) optimizes frame count first and route bits second. It takes the assumption vocabulary as input.

## A finite experiment in axiom induction

The new [learner](induce.py) saw three anonymous integer columns and a binary answer to each query. It used constants, addition, subtraction, multiplication, comparison with zero and conjunction. No roots, norms, named geometries or special formula for distances were available. The **observations changed** from decimal strings to comparison data. The geometry is recoverable here because the comparisons contain relational information.

The evaluator permuted the columns and generated triples $(x,y,r)$ with signed coordinates, nonnegative integer radius and $\gcd(x,y,r)=1$. Each primitive triple occurs once. Discovery used 617 triples with maximum absolute coordinate at most 5. Confirmation used 896 at 6–7 and extrapolation used 3,840 at 8–11. Symmetry-related examples are dependent. These are deterministic truth-table checks. The same generator produced all shells.

| Hidden comparison | Shortest degree ≤2 theory, restored variable names | Bits | Confirmation errors | Test errors |
|---|---|---:|---:|---:|
| Euclidean | $x^2+y^2\le r^2$ | 15 | 0 | 0 |
| Manhattan | All four choices of $\pm x\pm y\le r$ | 57 | 0 | 0 |
| Maximum coordinate magnitude | $x^2\le r^2$ and $y^2\le r^2$ | 23 | 0 | 0 |
| Fourth power | Four misleading quadratic inequalities | 57 | 4 | 32 |
| Shuffled Euclidean labels | No consistent conjunction | — | — | — |

The linear-only language found Manhattan and maximum-coordinate rules and could not fit the Euclidean labels. All four quadratic theories fit the discovery data exactly. The fourth-power failure was visible at confirmation. The original quadratic theory made 140 errors on a later, larger shell.

**Counterexample-driven expansion.** In an exploratory [follow-up](expand.py) I added the confirmation rows to discovery for failed or missing theories. No quadratic conjunction remained consistent with the fourth-power data. No single cubic clause fit either. Among 54,810 degree ≤4 candidates, just one single clause survived, $x^4+y^4\le r^4$. It made zero errors on **9,656 fresh triples** at 12–16. The shuffled control still yielded no single clause. This was bounded expansion specified by the analyst, with separate [outputs](expansion.json). No optimality claim over arbitrary cubic or quartic conjunctions follows.

### What is optimal here?

The fixed language has every monomial through the stated degree, including 1. A clause thresholds a signed sum of $k=1,2,3$ distinct monomials at zero. For $m$ monomials it costs $2k+\lceil\log_2 {m\choose k}\rceil$ bits. Codes `0,10,110` specify $k$, then come a fixed-width subset index and the signs. Each clause also pays one continuation bit, and a final zero closes the list. Grammar and data conventions are shared.

Remove every clause that rejects a positive training row. For each remaining clause $i$ let $C_i$ be the set of negative rows it rejects. With $R$ the remaining negative rows and $j$ any member, the exact minimum suffix length is

$$
V(\varnothing)=1,\qquad V(R)=\min_{i:j\in C_i}\{1+L(i)+V(R\setminus C_i)\}.
$$

Every valid cover needs a clause rejecting $j$. Put it first, then solve the smaller remainder. Conversely, any such choice and valid suffix cover $R$. This proves the recursion by finite induction. An uncovered negative certifies infeasibility. The table reports minimum length under this code and one tie-broken solution. A theory that predicts the observed predicate need not be an independent foundation for an entire geometry.

### Can the number of theories come from the data?

The [bridge](bridge.py) supplies H-ASA with finite commitments derived from the predicted answer to each observed query, in place of named tier flags. Two contexts conflict when they answer the same query differently. The solver only accepts routes consistent with all training observations. For four contexts with one, two or three distinct comparison rules, H-ASA returned respectively one, two and three frames. Exhausting all 15 context partitions verified these results. This case is easy because contexts observe the same queries and the grammar disallows an internal context switch. Context labels are supplied.

The [code comparison](bridge.json) separates frame count from vocabulary. For three distinct rules and one repeat, the routing table costs 11 bits, comprising a unary count and four two-bit assignments. Transmitting each distinct theory once gives

- **108 bits** with one global grammar, including the global/local flag and one degree indicator.
- **90 bits** with an individual degree indicator for each theory. Use the linear vocabulary for Manhattan and the quadratic vocabulary for the others. This saves 16.7% without changing the three predicates for nonnegative radii.

These are deliberately small prefix codes with two known grammars. The second scheme is also expressible in one overarching language with a charged selector. The 90-bit result concerns coding, while the three frames concern incompatible answers under a restricted context rule. Neither count is a property of the numbers alone.

## How far can the existing primitive layer shrink?

**Execution.** The [lowering experiment](ablate.py) rewrites four of the 16 operator tags in `FiniteMathGraph.eval_crystal_batch`. Square becomes self-multiplication, scaling becomes multiplication by a constant, sign becomes twice the step minus one, and the radial operator becomes a sum of two squares followed by the existing scalar implicit operator with the same offset and iteration count. These identities preserve the relevant order of arithmetic on finite float64 values with finite intermediate results. They leave the search macros available. The RBF and table backends are outside this count.

All four direct tests on 4,106 inputs apiece and all 176 fitted graphs passed bitwise output comparisons. On the 44 full-search models, expansion increased total nodes from 146 to 172. Summed median evaluation times rose about 8.1% in the first run and 2.5% in the replay. Both 16 and 12 opcodes still need four fixed-width bits. Fewer tags alone therefore give no guaranteed file-size or speed saving. Keep efficient implementations as compilation shortcuts.

**Search.** The primary benchmark ran 11 tasks on four paired seeds, 192 observations and two test blocks of 256 each. The projector split the 192 internally. One test block came from the original range and the other from larger absolute inputs. Exact here means maximum error at most $10^{-8}$ training standard deviations on both test blocks. Times sum the per-fit medians of three interleaved trials with one BLAS thread.

| Strategy | Total fit time | Exact fits out of 44 | Predictions changed vs full, out of 22,528 |
|---|---:|---:|---:|
| Full empirical projector | 2.947 s | 36 | 0 |
| Constant, variables and pair products including squares | 0.194 s | 12 | 13,824 |
| Disable iterative deepening | 0.677 s | 28 | 4,096 |
| Arithmetic first, reopen full on mismatch | 2.194 s | 36 | 0 |

The arithmetic arm also disabled smooth residuals, parity and gating. This comparison measures removing whole proposal paths. The two-stage strategy saved 25.5% on this mix and 20.1% in a replay. Retaining operators on demand preserves flexibility, though a failed first pass costs extra. In an exploratory [three-stage version](stress.py) with four fresh seeds, trying arithmetic, shallow and full search in order took 1.175 s versus 2.108 s. It gave bitwise-identical predictions on all 22,528 held-out inputs in that run.

**Why the shortcut is conditional.** For observations restricted to $x\in\{-1,0,1\}$, the full search chose $|x|$ and the early exit chose $x^2$. Both fit perfectly. On six new values their predictions differed by mean absolute 2.75. Either choice can be right. One measurement at $x=2$ distinguishes them. Even the full search missed a rare threshold exception in the primary benchmark, with mean error 1.265 training SD on rare in-range cases. All four strategies selected the null on all four shuffles. These synthetic mechanisms favor the available vocabulary. They cannot establish performance on music, biological sequences or the distribution of future scientific tasks.

## The next architectural change

Keep a small, explicit interpreter and treat useful larger operations as editable definitions. Charge the **entire** shared language once, then charge each rule, exception, precision, routing decision and residual. Allow nested definitions only through a finite acyclic dependency graph. Check an expansion against its definition before compiling a fast equivalent. Keep prediction time and search time as separate constraints.

For a specified query distribution, error target and resource budget, search over a language $G$, theories $A_1,\ldots,A_K$ and a routing rule $R$ using

$$
L(G)+L(K)+L(R)+\sum_j L(A_j\mid G)+L(D\mid G,R,A).
$$

Use an explicit, fixed reference code. Filter by independent prediction, rare-case and cost requirements. Preserve incompatible alternatives and seek a measurement where they differ before accepting an early exit. A macro earns retention when its savings on new tasks cover its definition and it meets the compute budget. If the candidate universe is finite, exhaustive search can certify a minimum relative to it. Otherwise report the best achieved code, its search budget and a bound when available.

**Open test.** The current study stops at generic arithmetic chosen in advance. A larger model could learn reusable operator definitions across unrelated tasks. The simplest test is to withhold an entire operator family from the initial library and compare frozen, learned and curated vocabularies at matched cost on a new domain. Include a task with observationally equivalent alternatives and a query that separates them. The biological and creative transfer tests remain open.

## Budget fix and verification

[BUG-FRAME-001](../../BUGS.md#bug-frame-001--an-infeasible-default-defeated-a-feasible-covering-assignment) let an over-budget one-frame default block an affordable two-frame solution. The [patch](https://github.com/jutaipal/self-abstracting-networks/commit/e6c9c2b73f259bf065e4a736b96769c3f9f346bd) checks minimum feasible cost, seeds the incumbent with an affordable assignment and compares alternative prices even for one-frame defaults. The new status `infeasible_total_budget` returns zero frames and no routes. The original search cap and greedy coloring above two frames remain. An odd cycle proves a lower bound of three and greedy coloring provides an upper bound. Neither guarantees exact global minimization in that regime.

Across 96 synthetic three-mechanism portfolios with deliberately randomized defaults and four total budgets each, exhaustive enumeration disagreed with the old output on 170/384 cases, including 129 budget overruns. The patch matched all 384. These frequencies describe the stress generator. [Before](budget_before.csv) · [After](budget_after.csv)

All 23 directly relevant existing tests and four new tests passed. A wider direct run preserved all 87 passes and the same single unavailable PyTorch test. The full pytest suite was unavailable in this environment. [Baseline log](tests_before.txt) · [Patched log](tests_after.txt)

## Reproduction

Run at the research branch root. The primary benchmark used Python 3.12.16 and NumPy 2.3.5. The first run loaded the Git-verified math modules alone. The replay loaded the package and produced byte-identical non-timing primary results, laws and observations. Additional runs reproduced the expansion and bridge outputs. Peak RSS for the primary benchmark was about 30 MiB, about 39 MiB on replay. Timing results are machine-dependent.

```bash
nohup env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash -eu -c '
d=experiments/axiom_induction
for task in ablate induce expand bridge stress
do
    python3 "$d/$task.py"
done
python3 "$d/run_direct_tests.py" tests/test_frame_consolidator.py tests/test_universal_math_graph_projector.py tests/test_finitist_graph_mdl_astra.py tests/test_finitist_graph_math_step3.py tests/test_frame_budget.py
' > axiom_induction.log 2>&1
```

The scripts write outputs alongside their source. Use a clean working copy to preserve the original timings. [Primary rows](ablation.json) · [Replay timings](timings_replay.json) · [Comparisons](observations.csv) · [Follow-up timings and alias test](stress.json). The [prior-work comparison](RELATED_WORK.md) explains which parts have direct precedents.
