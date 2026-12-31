# Graph writing as programming in a learned language

**Proposed research direction for SAN · 31 December 2026**

**Mission.** Given observations, a loss, a set of permissible queries and a finite budget, write a small executable graph for the particular problem. Across problems, learn which subgraphs deserve names and which tests distinguish rival programs cheaply. Measure progress by the cost of reaching a reliable solution on new problems, including the cost of learning and carrying the library.

## What should count as a subroutine?

A subgraph has typed inputs, outputs, explicit state, preconditions, resource limits and a way to test its behaviour in isolation. A useful primitive might transform a node field, take a masked neighbour step, combine two fields or revise a proposed decomposition. Represent an iteration by an initial state, a transition and a stopping rule. Distinguish convergence, truncation and failure. Keep the elementary expansion of each learned routine so it can be reopened and revised.

Cheap trials are attractive when a subroutine has a local specification. A candidate can also be useful only after composition. Two examples show why the search should run in both directions.

- In the [graph pilot](README.md), a two-hop masked expansion transferred from a bridge problem to parity on trees. On a triangle an adjacent vertex has an even-length walk via the third vertex despite its shortest distance being odd. This tiny test separates two plausible specifications. The [two-channel wave](dark_valley_search.py#L631-L646) is explicitly supplied in the diagnostic arm. Discovering it from the elementary operations remains an [open problem](OPEN_WALLS.md).
- In the [dimension pilot](finite_hasa/resource_geometry/mixed_dimension/residual_pilot/README.md), an accumulated basis and a list of independent orthogonal blocks can both reconstruct the input. They imply different dimensions for points in a later block. Test on both nested and disjoint objects. A reconstruction check alone cannot choose the right readout.

Use cheap local tests first. Also give some search budget to weak intermediate outputs in several different continuations. A failing mandatory invariant can eliminate a candidate. A poor standalone correlation generally cannot. When two programs agree on the finite probes, retain their definitions or enough information to regenerate them. Search for an admissible input where their predictions disagree. If none is available, report the ambiguity.

## What parallel computation buys

On this branch the [neural critic](dark_valley_search.py#L119-L212) can use CUDA. The [symbolic search](dark_valley_search.py#L837-L903) already caches intermediate expressions but loops over readouts and refits. For a fixed graph adjacency matrix A, independent candidate fields form the columns of H. One sparse matrix multiplication AH evaluates all neighbour sums at once. Batching by operator, state shape and precision lets different programs share this work. A candidate can reuse a cached output only with the same inputs, parameters, library version and execution semantics.

A practical first division of work leaves grammar expansion, bookkeeping and counterexample selection on the CPU. Test GPU batching of compatible fields, graphs, parameter trials and residual scores. Keep intermediate arrays on the device where feasible. Compare against a vectorized multicore CPU baseline and include packing, transfer, compilation, cache memory and unsuccessful trials. Test that changing unrelated batch members cannot change the answer or termination status. In particular, the [existing iteration cap](ir.py#L511-L523) depends on the largest graph in the batch.

A finite cost calculation helps decide when this is worthwhile. If K trials cost c each serially, a device runs P at once in time t per batch, and setup and transfer take h in total, the batch route wins in this model exactly when

$$
h + \lceil K/P\rceil t < Kc.
$$

Dependent stages must be charged separately. A larger batch may waste work after a solution has already been found. With b choices per step, a depth-L search can still contain $b^L$ leaves. In that simple model a P-fold speedup buys about $\log_b P$ extra levels. A reusable program can reduce the required depth, though adding too many routines also increases the branching factor. Charge both effects.

## First falsification

Run a paired two-by-two test of **fixed versus learned language** and **scalar versus batched execution**. First replay identical candidate lists and compare outputs with per-operation tolerances, failures, wall time and peak memory. Then run independent searches with the same time and memory limits. Freeze learned libraries before new tasks. Include an arm with equally many unused or shuffled routines, and an ablation removing the most reused routine.

Start with held-out graph families, odd cycles, the longer bridge and null targets. Include a small case that breaks a tempting shortcut. Report task success, queries, candidate evaluations, full refits, compile and transfer time, catastrophic error, amortized library cost and the fraction of solved tasks that survive a new counterexample. Separate discovery, validation and untouched tests. Replaying more programs on the same validation set can select increasingly convincing mistakes.

**Decision.** If batching only helps large frontiers, keep a CPU path for small ones. If the learned library helps only on examples reusing the same supplied template, narrow the claim to template reuse. If different programs still survive, use the next query to distinguish them. This is a proposal. No GPU timing or general synthesis result is claimed.

## Antecedents

- Alur et al. (2013), [Syntax-guided synthesis](https://dspace.mit.edu/entities/publication/bf74e326-5c4c-4a29-867a-cb0bd67fcc9f). A grammar constrains the programs being searched.
- Solar-Lezama, [Counterexample-guided inductive synthesis](https://people.csail.mit.edu/asolar/SynthesisCourse2020/Lecture10.htm). Constructive falsification with a specification. A finite empirical critic provides weaker evidence than a complete verifier.
- Ellis et al., [DreamCoder](https://arxiv.org/abs/2006.08381). Learning libraries of programs and a search policy across tasks.
- [Search-Based Regular Expression Inference on a GPU](https://arxiv.org/abs/2305.18575). A specialized parallel implementation. Its speedup cannot be assumed for this graph language.
