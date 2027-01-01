# Which distinctions survive the first cut?

2027-01-01 · Finite theory follow-up to [Recursive duality](RECURSIVE_DUALITY.md)

## A question about questions

Let X contain n distinct states. With all Boolean questions allowed, P = (X → Bool) has 2^n members. The higher-order type (P → Bool) has 2^(2^n) possible extensional functions. Repeating the construction builds a finite tower. This counts all possible functions. It gives no lower bound on the cost of evaluating a specified function. A higher-order graph writer that receives code can also distinguish syntactically different implementations of the same function. The count above concerns extensional questions only.

A useful member of the second type is evaluation at x, written E_x(p) = p(x). Suppose an answer sheet F claims to describe one state and must respect true, false, AND and OR. Exactly n sheets qualify, one for each state. To see why, the disjunction of all singleton questions is true. At least one singleton must therefore receive yes. Two distinct singletons cannot both receive yes, since their conjunction is false. Conjunction with the selected singleton then determines the answer to every question. Conversely, every E_x has these properties. For n = 4 the unrestricted counts are 4, 16, 65,536 and the coherent count at the final level is 4. Other functionals can be useful, for instance a rule testing if a predicate holds everywhere. They answer different questions and need not represent a single state.

This is the finite powerset case of [Stone duality](https://pi.math.cornell.edu/~dmehrle/notes/old/categorytheory.pdf#page=75). [FiniteQuestions.lean](FiniteQuestions.lean) proves the characterization and uniqueness with an explicit enumeration. See [verification](FiniteQuestions-verification.txt). No novelty claim. The hierarchy here concerns [functions taking functions as arguments](https://plato.stanford.edu/entries/type-theory/). In [Martin-Löf type theory](https://plato.stanford.edu/entries/type-theory-intuitionistic/), a universe classifies types. These iterated function types can stay in one universe closed under function formation. The counting argument does not require a new axiom system.

## What a graph can recover

A first representation c maps X to a set of codes. Even a complete answer sheet E_{c(x)} for the retained code distinguishes exactly the same pairs as c. In particular c(x) = c(y) implies H(c(x)) = H(c(y)) for any deterministic H, even if H returns another program. Changing the language may reduce the cost of extracting information already present. It cannot identify which of two merged original inputs occurred from the code alone.

Lean proves a useful test for an additional observation q. The pair (c,q) is lossless iff q separates every distinct pair that c merged. This criterion requires neither an inner product nor decorrelation. For example, for two independent fair bits a and b, save a and then ask for a XOR b from the original input. Either answer alone is independent of b. Together they determine b exactly. If the original input is unavailable, computing the second question from a alone is impossible. This is a reason to preserve access to finer evidence during abstraction.

## Exactly how many more bits at a given error?

Here is a paper proof for a scalar target f on a finite nonempty domain, absolute error e ≥ 0, unrestricted real reconstructions and arbitrary yes/no questions of the original input. It is separate from the Lean claims above.

In each nonempty cell c(x) = z let p_z be the maximum size of a subset of target values whose pairwise distances are all strictly greater than 2e. Then the minimum worst-case number of extra binary answers is

    ceil(log₂(max_z p_z)).

A reconstruction within e cannot serve two values separated by more than 2e. Thus each such subset requires at least p_z different transcripts in its cell. For the converse, take the smallest still uncovered value v, issue the reconstruction v+e for all remaining values through v+2e, and repeat. The successive starting values are strictly more than 2e apart, so there can be at most p_z groups. Send the binary group index within each cell, reusing indices across cells. This proves the bound in both directions. In particular, no extra information is needed exactly when every cell has range at most 2e. At e = 0 for an injective target, the largest cell size gives the answer.

This is an information budget with a known target and free encoding and decoding tables. A learning system cannot query unknown test labels. Actual measurements may be restricted or expensive. Use a violating pair to specify the next discrimination task, propose an observable feature, charge its acquisition cost and independently test whether it resolves the ambiguity. In noisy data an apparent discrepancy between labels need not mean that the latent targets differ. The finite theorem assumes known targets.

## Interpretation

There is a testable architectural hypothesis here. A learner can keep a cheap abstraction for routine predictions while using a second program to identify which lost distinctions matter and to plan selective remeasurement. Compare this against equal-cost postprocessing of the frozen code and against direct access to all available features. The result above supplies an ideal lower bound and a falsification condition. It is silent about how mathematical cognition arose in humans.

To reproduce the formal check with Lean 4.37.1, run `nohup lean -j1 -DwarningAsError=true FiniteQuestions.lean >FiniteQuestions.log 2>&1`. The theory uses no random sampling, fitted data or training runs.
