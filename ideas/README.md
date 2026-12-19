# Can one matrix operation create a shared hidden unit?

**Layer competition.** [Within- and between-layer co-firing](competition/README.md) and [a four-layer obstruction](competition/WORMHOLE.md). A shared response can survive while the rare contrast disappears. Co-firing alone was a weak predictor of the benefit of a shortcut.

19 December 2026 · [Research log](LOG.md)

Start with a trained layer. Can it discover which of its own connections implement the same rule, replace them with a smaller computation, and keep genuine exceptions? A compact developmental program motivates looking for a repeated local operation. Universal approximation concerns expressivity. Evolution and genome size give no bound on how short a successful learning rule must be.

## Autonomous abstraction

The objective is to let a learner recognise an unnecessarily specific representation, propose a simpler shared rule, and preserve supported exceptions. A small global loss can hide the loss of a rare mechanism. Score the common rule and the exceptions separately on independent cases. Keep a reversible correction until the proposed simplification survives both checks.

The [projection experiments](../replay_lab/REPORT.md) exposed a missing step. Supplying paired nuisance changes made a useful matrix edit possible. The same assumption erased useful variation on translated digits. Can the learner discover valid equivalences and the layer at which they hold from ordinary observations?

A **wormhole in training time** is a coordinated edit that reaches the same independently verified behaviour sooner, including discovery and checking costs. Known identities such as composition, inverse images and distributivity suggest which edits to try. [A small graph test](routes/README.md) separates knowing the right answer as an evaluator from using it as a learner. It tests discovery within a given family. Discovering the family itself remains a separate objective.

**Mining paths inside a trained network.** [Measured replacements and two output moments](paths/README.md). A common feature emerged alongside stronger co-firing. Signed path changes were better indicators of whether one edge could replace a group of branches. Two output moments sometimes exposed a compact rule and exception, with a rare-case failure under weak distraction.

**Matrix alternatives.** [Parallel networks, alternating edits and a rare sign switch](parallel/README.md). An edit built from noisy labels matched two-network agreement in the pilot. Multiplication exposed a hidden exception, and alternating projection recovered discrete structure on fresh cases. [Independent replication and the continuous control](parallel/BANDS.md) · [RTX 3060 testbed](parallel/README.md#run-on-the-rtx-3060)

## Earlier findings

**New nonlinear result.** [Can a trained ReLU network expose the rules it missed?](nonlinear/README.md) A signed matrix of the trained layer revealed useful directions, but their activation thresholds needed revision. On a rotated synthetic problem the original network recovered 0/24 rare changes in slope, the compact refit recovered 23/24 and a direct data estimate with the same refit recovered 22/24. On handwritten digits the edit compressed the network but gave no consistent predictive gain.

**Earlier linear finding.** Compare the signed effects of inputs, pool those that agree, then let each input combine the resulting profiles. Keep a private correction where the shared model misses a supported effect. On a synthetic layer with overlapping outputs, pooling before spectral projection reduced error by **29.5%** versus a tuned spectral control and raised rare-effect recovery from **67.4% to 83.8%**. With multiple rules per input, most of the improvement came from projection itself. [Results and controls](COMPOSE.md)

## Four directions

- **Send a signal forward, back and forward again.** Test the cubic map $S \mapsto SS^\top S$ on a degree-normalised layer. If two inputs have similar effects, each can predict the other's connections. Ask whether a small coherent rule survives alongside larger rules. [What worked and what failed](LAYER.md).
- **Recover the ordering between particular and general.** For binary activity $H$ with examples in rows, estimate $P(j\mid i)=(H^\top H)_{ij}/(H^\top H)_{ii}$. If “terrier” implies “dog” much more often than the converse, orient the edge. Collapse exact ties and remove transitive edges to get covers. Test on withheld counterexamples and compare with symmetric correlations. Approximate implications can cycle.
- **Separate an exception from an echo.** Mask one connection and predict it from alternating three-edge paths that cannot reuse it. A reproducible discrepancy on fresh observations warrants a private connection. Compare against the unconstrained cube, which can copy an edge back to itself.
- **Learn the same local update everywhere.** A small shared network could map support, agreement of forward and backward predictions, and residual uncertainty to a pooling weight. Freeze it and transfer across widths and tasks. Require improvement over an explicit rule before adding that complexity.

## First experiment

The [earlier partition search](../archive/quotient_hasse_partitions.py) enumerates groupings. The [earlier algebraic rewrite](../archive/algebraic_graph_rewrite.py) fits low rank plus sparse residuals. Here we ask a narrower question. Can simple normalisation make a small rule as visible as a large one without supplying either group?

For a matrix of supported weights $B$, let $D_r,D_c$ be diagonal absolute row and column sums. Form $S=D_r^{-1/2} B D_c^{-1/2}$ with zero inverse for empty rows or columns. One step $SS^\top S$ cubes each singular value. A signed rank-one block with disjoint input and output support has normalised singular value one whatever its size or gain. Its two factors give one hidden unit. Nuisance modes with values below one decay. A single isolated spurious edge also survives, and overlapping rules can be lost.

**Initial test plan**

1. Count reciprocal pairs and rectangles (two senders with two shared targets) in the published worm chemical graph and comparably sized trained recurrent layers. Compare each to its own directed degree-preserving rewires. This checks structural motivation only.
2. Learn a noisy linear map from observations. Compare the normalised operation with ordinary singular-value truncation, entrywise shrinkage and a matched version without normalisation. Use validation for tuning. Score clean prediction, weak rules, private exceptions, and compactness. Include overlapping and unstructured controls. Keep negative results.

Related work includes [bipartite spectral co-clustering](https://www.cse.iitb.ac.in/~soumen/readings/papers/Dhillon2001BipartiteSpectral.pdf), [three-step link prediction](https://doi.org/10.1038/s41467-019-09177-y) and [local low-rank completion](https://www.jmlr.org/papers/v16/kiraly15a.html). No priority claim for these operations.

## Evidence and code

1. [Connectome comparison](CONNECTOME.md) · The worm chemical graph contained 2.10 times the expected rectangles versus 1.00 for the five trained RNNs under their own degree controls.
2. [Algebra and proof](THEORY.md) · A normalised cube can extract one unit per coherent component. Adding or removing one direction gives a measurable change in abstraction.
3. [First test](LAYER.md) · A raw cubic pass fails on overlapping outputs.
4. [Signed pooling](POOL.md) · Thresholding the agreement matrix gives a compact executable layer, but one template per input is too restrictive.
5. [Combining templates](COMPOSE.md) · With several rules per input, let the input use their span. On scrambled controls validation rejects projection.
6. [Nonlinear layer and recursive growth](nonlinear/README.md) · Extract directions from a network's weights or add them one at a time from its unexplained errors. [Derivation and limits](nonlinear/ALGEBRA.md).

The first linear tests use synthetic input identities and known noise scales. The nonlinear tests learn directions from continuous inputs. The connectome comparison motivates a hypothesis about structure. It does not establish that an animal implements the operation.

For replication use Python 3.12 and NumPy 2.3.5. The graph test also uses SciPy 1.17.0 and scikit-learn 1.8.0. Each linked note includes its command. Run `OPENBLAS_NUM_THREADS=1 python -m unittest -v test_ideas` from this directory to check the algebra, executable rewrite, graph constraints and result counts.
