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
