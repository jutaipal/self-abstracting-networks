# One checker and two local assumptions

Research note for the finite SAN projector, 31 December 2026. The question is whether multiple solutions can force two different axiom systems. This is a construction within dependent type theory. No new foundational axiom is proposed.

## The distinction to make first

For each task x fix a finite ordered collection of candidates L(x), a common executable checker C(x,w), and a public specification. A candidate can be a mathematical expression or graph with data attesting to the error, size and execution bounds. The solution type consists of the candidate, its membership in L(x) and evidence that C(x,w) accepts. Keep the candidate and its evidence available to the next level of SAN. Merely knowing that a solution exists does not give that level a program to run.

Three questions have different answers.

* Can we return one checked solution?
* Can we retain every checked alternative, including different mechanisms?
* Can we find an answer before the budget expires?

Multiple solutions are possible inside one calculus. Two calculi can also give different proofs of the very same output. The count of witnesses by itself determines neither the number of assumptions nor the minimum cost.

## Complementary assumptions

Let P stand for a disputed additional assumption. Work in one background theory. Keep P and its negation in separate contexts. Suppose each context proves that at least one candidate in the same public list passes the same checker. No agreement between their witnesses is required. Search the list without consulting P. If the search failed, the first conditional proof would imply the negation of P, which activates the other conditional proof and contradicts failure. The finite search therefore supplies a witness. Filtering the list supplies all accepted witnesses in the stated universe.

The construction uses the decidability of the check, not a decision about P. It cannot decide an arbitrary proposition this way. The checker must be independent of the disputed assumption. The cost of searching the complete list can be prohibitive. This leaves room for two specialised methods to offer genuine computational savings.

## What the existing SAN proofs establish

[Gemini's nucleus at 3bb8e4e6](https://github.com/jutaipal/self-abstracting-networks/blob/3bb8e4e617c2fc404c5078daaeac615bd2ae8fa2/adversarial_self_abstractor/proofs/BimodalGaugeTypeTheory.lean) proves useful facts about additive error and decompositions of integer-valued functions. Its two components admit arbitrary target tables and externally supplied costs. The pure representations (target, 0) and (0, target) follow by construction. The last theorem takes coverage as the premise hDual. Distinct axiom systems would require at least explicit rules, judgments and a statement about how the conclusions transfer. A categorical pushout would also require its universal property.

The [previous routing theorem](TWO_FRAMES.md) addresses the distinct question of choosing a solver under limited observations. A joint checker does not make an unfamiliar task cheap.

## When two frames are necessary and sufficient

[FrameCover.lean](FrameCover.lean) treats a finite list of **solutions to retain**, rather than just one winning solution per task. Start with independent binary assumptions. A frame assigns a truth value to each assumption. A checked route to a solution records the literals it uses. A star leaves that assumption free. A route can be used under any assignment extending its row. Conflicting assumptions live in different local contexts. Statements about the outside world still need the common checker or explicit conditions.

Join two rows if one requires a literal and the other requires its negation. Then

1. One frame suffices precisely when there are no edges.
2. Two frames suffice precisely when the conflict graph is bipartite.
3. Exactly two are needed when there is an edge and the graph is bipartite.

**Proof.** Color each row by a supporting frame. Conflicts cannot share a color. Conversely, within each color set a bit to true when a row requires it and to false otherwise. Any unsatisfied negative literal would witness a same-color conflict. This explicitly constructs both frames.

For example, rows `0**`, `1**`, `*0*` each admit several assignments. Frames `000` and `100` suffice, and no single assignment works. In contrast `00*`, `1*0`, `*11` are pairwise incompatible. Every row still admits two assignments, but three frames are necessary. If the last solution has another admissible proof with requirements `*00`, selecting it removes the obstruction. The theorem `alternatives_iff` characterises this search by choosing one admissible row per solution and two-coloring the selected rows. A single failed coloring after fixing proofs prematurely does not establish impossibility.

For general finite theories, joint inconsistency may require three or more rows. With a specified finite set of admissible frames, mark each minimal subset of solutions having no common supporting frame as a forbidden subset. Two frames suffice exactly when the solutions can be colored in two colors with no monochromatic forbidden subset. Otherwise one color class would contain a minimal unsupported subset. Conversely any supported class avoids all such subsets. This last argument is on paper. With fixed proof rows of independent literals, all minimal conflicts are pairs.

## Implications for the abstractor

Freeze the task family, observable distinctions, error tolerance and admissible cost model. An alternative proof can preserve a solution at lower cost or let it coexist with more other solutions. Retain a short list of alternatives with different requirements before global consolidation. Distinguish the cost of finding the coloring from the cost of executing its solutions. Shared setup, aggregate memory limits or logical implications can invalidate the independent-literal model. Test such joint constraints directly.

If multiple implementations are meant to count as one solution, fix a public equivalence criterion. Equality on a complete finite observation table is transitive. Pairwise closeness at a fixed tolerance generally is not. A witness may instead be judged against a common target at that tolerance. Theorems about the declared list give no completeness guarantee for unenumerated solutions.

## Foundations and prior work

- [Martin-Löf type theory](https://plato.stanford.edu/entries/type-theory-intuitionistic/) motivates dependent witness types. The [HoTT book](https://homotopytypetheory.org/book/) sections 2.10 and 3.7–3.8 distinguish equivalences of types, mere existence, and chosen data. Approximate observational agreement is a separate relation.
- [The axiom of choice](https://plato.stanford.edu/entries/axiom-choice/) distinguishes ZF from ZFC. Omitting AC leaves ZF, while adding its negation gives a different theory. Applying the conditional proof with P = AC is a schema. We did not formalise set theory here. A fixed finite list of decidably checked candidates needs no general choice principle.
- The binary conflict construction appears in [Combinatorial Haplotyping Problems, §1.2](https://users.dimi.uniud.it/~giuseppe.lancia/psdir/confermaordinario/bookchapter/combhapchapter.pdf). Our use of alternative proof requirements for SAN is a research proposal. No priority claim.
- [LocalAssumptions.lean](LocalAssumptions.lean) constructs a witness by finite scan. When the two conditional arguments name explicit candidates in advance, `selectPair` needs only one check. It also distinguishes a shared criterion from a criterion that changes with the branch.

The two files were checked independently in Lean 4.37.1 with warnings treated as errors. See the [extraction log](LocalAssumptions-verification.txt) and [coverage log](FrameCover-verification.txt). Neither file uses `Classical.choice`. Some proofs depend on Lean's propositional extensionality or quotient soundness. To repeat, run `nohup lean -j1 -DwarningAsError=true FrameCover.lean` and similarly for `LocalAssumptions.lean`. The formalisation is internal to Lean and supplies no performance evidence about the Python implementation.
