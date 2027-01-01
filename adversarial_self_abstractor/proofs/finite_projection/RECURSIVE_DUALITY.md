# Two sides, two choices, or two sufficient answers?

Finite theory note, 2027-01-01. This extends [the portfolio review](FRAME_REVIEW.md). Four subsequent changes on [the API branch through 2bf22201](https://github.com/jutaipal/self-abstracting-networks/compare/27ae52ec...2bf22201) concern cross-modal and long-tail modelling. They leave the reviewed projector and consolidator unchanged.

## What survives an arbitrary change of names?

Fix a finite set of requirements and a finite library of executable graphs. Let R(t,g) mean that graph g meets requirement t under a common checker. Freeze the error tolerance, domain and resource contract first. Instead of identifying a formula with one preferred graph, preserve all witnesses.

- M(S) consists of the graphs passing every requirement in S.
- C(P) consists of the requirements passed by every graph in P.

Then P ⊆ M(S) iff S ⊆ C(P). Both maps reverse inclusion. Strengthening the specification shrinks the set of implementations. Enlarging the set of implementations shrinks their common guarantees. Starting with S and returning via C(M(S)) gives a closure. Repeating that round trip changes nothing. On closed families the maps are inverse and order reversing. This gives an exact meaning to a hierarchy of abstractions ordered by inclusion. Renaming the tasks and graphs preserves the construction. No line, metric or physical dimension enters.

This is the established polarity of [formal concept analysis](https://link.springer.com/book/10.1007/978-3-031-63422-2). The [Lean file](TaskGraphPolarity.lean) proves the key implications, including exact preservation of the model family, with [dependency log](TaskGraphPolarity-verification.txt). No claim of novelty.

**Counterexample to counting axiom systems.** Give each task precisely one acceptable program with the same name, so R(t,g) means t = g. The same two-sided law holds. Every task name must occur in a covering library, however large the collection. A separate logical fact is that for decidable A, proofs of P from A and from ¬A yield P by cases. Opposing assumptions may produce different witnesses. Neither result entails that two axiom systems cover mathematics.

**For SAN.** Before trusting an inferred guarantee, require a surviving witness. If every candidate fails the existing requirements, all further statements hold vacuously in the empty family. If only a subset of surviving graphs was discovered, their apparent common guarantees can be too strong. Give the adversary a precise job. Find a graph satisfying S that violates the candidate guarantee, or prove the bounded catalog exhausted. A failed search is inconclusive.

The incidence relation here is fixed. Adding observations, changing the tolerance or expanding the graph language changes the closure operator. Iterating that learning process can still be useful. It has no logarithmic convergence law from polarity alone.

## Where the logarithm comes from

Let X be a nonempty set of tasks, A a set of possible answers (which may name shared graphs), and fits(x,a) the fixed acceptance rule. A k-entry indexed solution supplies a selector i(x) < k and a table a such that fits(x,a[i(x)]) always holds. Answers may overlap in validity. Let K be the least possible k. Think of accepting any answer within tolerance rather than identifying x uniquely.

[BinaryDispatch.lean](BinaryDispatch.lean) proves a precise equivalence for **unrestricted binary predicates**. See [verification](BinaryDispatch-verification.txt).

> A correct binary decision tree of worst-case depth at most d exists iff an indexed solution with at most 2^d entries exists.

**Lower bound.** List the leaf slots of a tree, including repetitions. Following a route gives an index into the list. A tree of depth d has at most 2^d slots. Thus K ≤ 2^d.

**Construction.** Pad the table to 2^d and split the index interval in half until one slot remains. Lean verifies the selected answer exactly, d comparisons and 2^d leaf slots. There are 2^d−1 internal decisions. At d = ⌈log₂ K⌉ the padded table has fewer than 2K slots. The order is on temporary addresses. The original tasks need no order, coordinates or metric.

**Accounting.** For a supplied selector costing S, cache its answer once. This gives S plus d comparison costs and terminal evaluation. The Lean predicate tree itself mentions the selector at each level. Without caching it can cost d evaluations for d ≥ 1. Count address width, code for S and shared leaf storage when pricing bits. A direct indexed lookup can be faster. A walk through a graph of such dispatches incurs the sum of local depths along the visited path if no dispatch is revisited, or the sum over visits otherwise. Preserve sharing by directing terminal references to the original continuations. This argument gives no bound on discovering a selector or on the cost of an arbitrary predicate.

For b possible outcomes per question the same counting argument gives ⌈log_b K⌉ with arbitrary partitions. If a scale N indexes problems with K proportional to log N, depth is of order log log N. This extra logarithm needs an independent relationship between N and the number of necessary answers. It does not follow from composing two opposite maps.

Related work on [restricted questions](https://yuvalfilmus.cs.technion.ac.il/Papers/frugal.pdf) studies the cost of identifying a hidden item. [Javdani et al. (2014)](https://proceedings.mlr.press/v33/javdani14.pdf) treat overlapping decision regions. Here we use exact worst-case path length under fixed acceptance constraints. No empirical training or performance claims are involved.
