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
