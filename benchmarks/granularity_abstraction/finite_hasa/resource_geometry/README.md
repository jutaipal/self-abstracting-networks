# Resource-dependent geometry of abstraction

**Promising direction for SAN · 31 December 2026**  
[Finite state guarantees](../README.md) · [Parent mission](../../MISSION.md) · [Pilot results](summary.txt) · [Raw lengths](lengths.tsv)

Can a learner predict which distinctions it can afford to forget, and recover a distinction when the useful actions change? A useful representation may preserve a simple decision even if it loses information about the original input. Conversely, an invertible encoding can make extracting the answer expensive.

## Three different questions

1. **Information.** On a fixed finite population, deterministic $A$ refines $C$ if $C=f(A)$ for some map. Identify mutually recoverable encodings. This yields a partial order. Its Hasse diagram retains immediate refinement relations. The full partition space is a lattice. A restricted menu need not contain its meets or joins.
2. **Resources.** Given an agreed loss on the target, a particular population and a specified finite family of permitted transformations, define

$$
d_B(A\to C)=\min_{f:\,\mathrm{cost}(f)\le B}
\mathbb E\,\ell_C(f(A),C).
$$

Take the empty minimum as infinite. Charge the decoder and any stored table or injected prior, and disclose the data available to fit it. Compare description length, inference time and acquisition cost separately. Increasing a nested budget cannot increase this optimum. The quantity is directed and need not satisfy a triangle inequality. Even exact conversion under a fixed budget need not be transitive because two conversions can cost more than one budget. A single finite search run gives an achievable cost and error, with no evidence of global optimality by itself.

3. **Computation.** Record feasible operations, including multi-input operations, as a separate graph of possible edits. Search cost, deployment cost and loss can differ across paths to the same information. Continuous tuning of the parameters of a particular graph can coexist with discrete changes of its structure. Preserve dormant alternatives and the information needed to undo a merge. Charge that storage.

### A finite reason to reverse merges

For the scalar potential values $0,2,3,5$ at A, B, C, D, require all differences to be preserved to absolute tolerance $e$. By the [diameter criterion](../FiniteHASA.pdf), the scores within each group must span at most $e$. We enumerated all 15 partitions.

| Tolerance | Unique minimum-label partition | Labels |
|---|---|---|
| 0 | A / B / C / D | 4 |
| 1 | A / BC / D | 3 |
| 2 | AB / CD | 2 |

Only BC is initially mergeable at tolerance 1. At tolerance 2, retaining BC excludes both remaining states from its group and leaves A and D too far apart to merge. The optimum with fewer labels requires undoing BC. This is a finite worst-case example related to the broader question of successive refinement [1]. It precludes a universally optimal merge-only chain. It says nothing about how often reversal pays in any particular dataset.

## A polygon through the distinctions that matter

The user's idea is to measure the circumference of polygons with different numbers of vertices. Here the vertices are increasing samples of states from a fixed population. Each sample must be visited in full, closing the tour. Choosing only the easiest points from an existing cloud would answer a different question.

A random ordering of $n$ IID states gives expected perimeter $n\,\mathbb E\,d(X,X')$, since each edge joins two independent draws. Its slope alone cannot identify dimension. For a shortest Euclidean tour through uniform samples of a fixed full-dimensional bounded region, the classical growth scale is $n^{1-1/d}$ for $d\ge2$ [2]. A line has exact closed-tour length twice the sample range. A fitted slope $\alpha$ of log length against log count suggests $\hat d=1/(1-\alpha)$ in that regime. The transformation is unstable near one. A slope from a small sample, a nonuniform cloud, or an unfamiliar distance is a diagnostic, not a guarantee [3,4].

**Which distance should SAN use?** The conversion cost above compares representations. For a polygon we instead need distances between states. For a common finite action menu $\mathcal A_B$, including any useful probes or continuation plans, let $V_a(x)$ denote net utility at state $x$. Set

$$
\rho_B(x,y)=\max_{a,b\in\mathcal A_B}
\left| [V_a(x)-V_b(x)]-[V_a(y)-V_b(y)] \right|.
$$

This is the range across actions of $V_a(x)-V_a(y)$. It is a pseudometric because it is the maximum of absolute differences in a fixed vector of pairwise advantages. Common state-dependent offsets cancel. Keep the same menu across states, or explicitly encode infeasibility. Use compatible utility units and budgets. When extra actions become available, earlier distinctions may become important even if the raw geometry stays fixed.

### Finite connection to the cost of abstraction

If action $a$ maximizes value at $x$, and $b$ at $y$, then

$$
V_b(y)-V_a(y)
\le [V_b(y)-V_a(y)]-[V_b(x)-V_a(x)]
\le \rho_B(x,y).
$$

Thus a group of diameter at most $e$ can share any representative's best action with regret at most $e$. This is sufficient. States with a common winning action can have arbitrarily different margins.

There is also a direct finite bound. For **any** tour of length $L$ and $e>0$, start a new group whenever the next edge would make the within-group path longer than $e$. By the triangle inequality, each group has diameter at most $e$. Each cut consumes a disjoint path of length strictly greater than $e$ including its cut edge. Thus at most $\max(1,\lceil L/e\rceil)$ groups suffice. This bounds the size of an achievable menu of representative decisions. The selector itself may still be expensive.

If every action value has simultaneous estimation error at most $\eta$, each pairwise advantage has error at most $2\eta$, and $\rho_B$ has error at most $4\eta$. Using the empirical best action of a representative with empirical diameter $e$ gives true regret at most $e+2\eta$ by applying the preceding inequality to the empirical values first. These statements require an error bound from outside the tour construction.

## Small construction check

The same uniform six-coordinate sample is used for every budget. At budget $b$ the available actions are the two signs of each of the first $b$ coordinates, with supplied values
$V_{j,\pm}(x)=x_6^2 \pm (x_j-1/2)/2$. Then $\rho_b(x,y)=\max_{j\le b}|x_j-y_j|$ exactly. The common offset vanishes. The pilot checks this algebra against explicit action values and measures length growth on nested samples of 64, 128, 256, 512 and 1,024 states. It also measures raw Euclidean input distances. Independent seeds run from 20261231 through 20261238 inclusive.

| Geometry | Median tour dimension | Range across seeds | Median tree dimension | Median random-order slope |
|---|---:|---:|---:|---:|
| 1 active coordinate | 1.004 | 1.000–1.019 | 1.004 | 1.026 |
| 2 active coordinates | 1.929 | 1.904–2.060 | 1.971 | 1.013 |
| 3 active coordinates | 2.877 | 2.616–3.014 | 2.924 | 1.020 |
| 6 active coordinates | 5.054 | 4.970–5.822 | 5.322 | 1.006 |
| Raw 6D input | 5.258 | 5.042–5.768 | 5.498 | 1.007 |

The method starts with a minimum spanning tree (MST), walks its preorder and shortens the closed tour with two deterministic 2-opt sweeps. For metric distances the tree length is at most the optimal circumference and doubling the tree and skipping repeated vertices gives a tour at most twice that length. The factor bound preserves a limiting log-growth exponent when it exists. It does not guarantee a reliable finite slope. We checked the bounds against exhaustive tours for 40 eight-point cases. The larger tours are approximate.

The program fits each seed separately by least squares on log length versus log count. The ranges are descriptive. Nested samples are dependent. The results show downward bias at six dimensions. The random control estimates a slope near one irrespective of dimension. The tree alone is competitive and cheaper here. A change in raw distance scale can change the intercept without changing the slope.

**Scope.** The action values were supplied, so intrinsic dimension was controlled by design. The pilot tests the estimator in a transparent setting. It provides no evidence yet that learning a metric improves SAN or that dimension is the optimal number of features. A costly decoder, rare events, task structure, measurement noise and insufficient coverage may all change what can safely be compressed. For example, adding action-dependent constants that force one action always to win need not change any distance between states. One action can then suffice even with a high geometric dimension.

## Multiple objects in high dimensions

The [mixed-dimension follow-up](mixed_dimension/README.md) compares polygon scaling, MST, SAN TwoNN, neighbour likelihood, PCA and disjoint chord angles in 1,024 coordinates. For nested objects, neighbours of a rare 32-dimensional point often came from another object. Test several possible memberships and scales before using local dimension to guide a merge. The finite decision bound above requires no estimate of intrinsic dimension.

## Next discriminating experiment

- **Goal.** Decide whether changes in the geometry of action advantages predict when to split, merge, measure or revive a dormant feature.
- **Where this stops.** No attempt was made to infer counterfactual utilities from partial observations. The pilot uses no production models.
- **Clues.** Measure decision regret per resource budget. Include a new action that requires a previously irrelevant input, a common offset and a case with a constant winning action. Random order is a negative control for the length exponent.
- **Candidate approach.** Cross-fit independent action evaluations, keep unavailable values unknown and examine local slopes across scales. Compare raw and decision distances using the [existing TwoNN and correlation-integral implementation](https://github.com/jutaipal/self-abstracting-networks/blob/6f0118bfa752ffbda6957c86f52aaa635c2d7545/san/hasa/intrinsic_dimension.py), the MST alone and short tours. The conversion cost above is generally asymmetric, so feeding it into a metric tour algorithm without a justified transformation would invalidate the bound.
- **Smallest test.** Compare reversible and merge-only decisions on new held-out groups at matched budget, with shuffled action outcomes within exchangeable groups. Record rare-case failures, regret, memory, query and search costs. Keep the geometry advisory until it earns its cost against direct regret estimation.

## Reproduce

Run in a scratch copy of this directory with a C compiler, Python, NumPy and SciPy. The original check used GCC 14.2, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Two runs produced byte-identical tables and summaries in that environment. Compile and run in a scratch copy to preserve the recorded files. The pilot materializes dense distance matrices and is intended for these small samples.

```bash
nohup bash -eu -c '
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
here=$PWD
work=$(mktemp -d)
echo "$work"
cc -Wall -Wextra -O3 -std=c99 -shared -fPIC tour.c -o "$work/tour.so"
cd "$work"
python3 "$here/pilot.py" ./tour.so > summary.txt
diff -u "$here/summary.txt" summary.txt
cmp "$here/lengths.tsv" lengths.tsv
' > replay.log 2>&1
```

## Related work

1. Equitz & Cover (1991). [Successive refinement of information](https://isl.stanford.edu/~cover/papers/paper94.pdf). Classical rate-distortion setting.
2. Beardwood, Halton & Hammersley (1959). [The shortest path through many points](https://doi.org/10.1017/S0305004100034095).
3. Costa & Hero (2004). [Geodesic entropic graphs for dimension and entropy estimation](https://web.eecs.umich.edu/~hero/Preprints/GeodesicEntropicGraphs.pdf).
4. Kim, Rinaldo & Wasserman. [Minimax rates for estimating the dimension of a manifold](https://arxiv.org/abs/1605.01011). Uses a travelling-salesman path statistic under specific assumptions.
5. van Rooyen & Williamson (2014). [Le Cam meets LeCun](https://arxiv.org/abs/1402.4884). A decision-theoretic account of feature representations. The budget-constrained conversion loss proposed above has its own definition.
