# Can one matrix operation create a shared hidden unit?

19 December 2026 · [Research log](LOG.md)

Start with a trained layer. Can it discover which of its own connections implement the same rule, replace them with a smaller computation, and keep genuine exceptions? A compact developmental program motivates looking for a repeated local operation. Universal approximation concerns expressivity. Evolution and genome size give no bound on how short a successful learning rule must be.

## Four directions

- **Send a signal forward, back and forward again.** Test the cubic map $S \mapsto SS^\top S$ on a degree-normalised layer. If two inputs have similar effects, each can predict the other's connections. Ask whether a small coherent rule survives alongside larger rules. **First experiment below.**
- **Recover the ordering between particular and general.** For binary activity $H$ with examples in rows, estimate $P(j\mid i)=(H^\top H)_{ij}/(H^\top H)_{ii}$. If “terrier” implies “dog” much more often than the converse, orient the edge. Collapse exact ties and remove transitive edges to get covers. Test on withheld counterexamples and compare with symmetric correlations. Approximate implications can cycle.
- **Separate an exception from an echo.** Mask one connection and predict it from alternating three-edge paths that cannot reuse it. A reproducible discrepancy on fresh observations warrants a private connection. Compare against the unconstrained cube, which can copy an edge back to itself.
- **Learn the same local update everywhere.** A small shared network could map support, agreement of forward and backward predictions, and residual uncertainty to a pooling weight. Freeze it and transfer across widths and tasks. Require improvement over an explicit rule before adding that complexity.

## First experiment

The [earlier partition search](../archive/quotient_hasse_partitions.py) enumerates groupings. The [earlier algebraic rewrite](../archive/algebraic_graph_rewrite.py) fits low rank plus sparse residuals. Here we ask a narrower question. Can simple normalisation make a small rule as visible as a large one without supplying either group?

For a matrix of supported weights $B$, let $D_r,D_c$ be diagonal absolute row and column sums. Form $S=D_r^{-1/2} B D_c^{-1/2}$ with zero inverse for empty rows or columns. One step $SS^\top S$ cubes each singular value. A signed rank-one block with disjoint input and output support has normalised singular value one whatever its size or gain. Its two factors give one hidden unit. Nuisance modes with values below one decay. A single isolated spurious edge also survives, and overlapping rules can be lost.

**Tests planned before running the comparisons**

1. Count reciprocal pairs and rectangles (two senders with two shared targets) in the published worm chemical graph and comparably sized trained recurrent layers. Compare each to its own directed degree-preserving rewires. This checks structural motivation only.
2. Learn a noisy linear map from observations. Compare the normalised operation with ordinary singular-value truncation, entrywise shrinkage and a matched version without normalisation. Use validation for tuning. Score clean prediction, weak rules, private exceptions, and compactness. Include overlapping and unstructured controls. Keep negative results.

Related work includes [bipartite spectral co-clustering](https://www.cse.iitb.ac.in/~soumen/readings/papers/Dhillon2001BipartiteSpectral.pdf), [three-step link prediction](https://doi.org/10.1038/s41467-019-09177-y) and [local low-rank completion](https://www.jmlr.org/papers/v16/kiraly15a.html). No priority claim for these operations.
