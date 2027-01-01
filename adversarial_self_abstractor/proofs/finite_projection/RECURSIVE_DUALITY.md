# Two sides, two choices, or two sufficient answers?

**Result.** Two sides of a relation give a genuine duality. Two outcomes of a question give binary branching. Two available answers can be inefficient. The last section gives the precise condition for pruning answers without losing worst-case feasibility across subproblems.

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

## Two final answers can be arbitrarily slower than three

[ThirdAnswer.lean](ThirdAnswer.lean) proves both optimal depths, including matching programs, for each finite n ≥ 1. [Verification](ThirdAnswer-verification.txt) uses no choice axiom. This is a counterexample to a uniform efficiency guarantee for limiting the **terminal repertoire**, even when the coverage minimum is two. All questions in both programs have two outcomes.

There are n+2 flags. At most one is on. The only observation allowed at each step is reading an individual flag. All reads have unit cost. A plan may adapt, repeat questions and use any integer constants as terminal predictions. The absolute error may be at most one on every input.

| Input | Target | Acceptable answers among A = −2, B = +2, C = 0 |
|---|---:|---|
| Left flag | −2 | A |
| All flags off | −1 | A or C |
| Any one of n spike flags | +1 | B or C |
| Right flag | +2 | B |

**Two answers cost exactly n+1 reads in the worst case.** The anchors at −2 and +2 force distinct answers. The quiet input cannot share the right answer. It must therefore use the left answer, which cannot cover any spike. On the quiet path every spike and the right flag must be read. Otherwise one of those inputs follows precisely that path and gets an invalid answer. Testing the right flag and all spikes attains the bound.

**Three answers cost exactly two reads.** Ask left, then right if needed. If neither holds, emit 0. Both interior targets allow it. For the lower bound, the quiet path either shares its answer with the left anchor, already forcing n+1 reads, or must distinguish both anchors. This proves optimality even against an unlimited terminal library. Both constructions have worst-case error exactly one. The quiet-path argument also applies to deterministic programs with memory and shared continuations that are charged for every flag read. Lean formalizes the tree version.

Forget all numbers and keep just the three answer names and the table of acceptable memberships. The same proof works. The crucial structure is overlapping validity. C covers a group of inputs that would be expensive to separate. C is dispensable for coverage, valuable for routing. It supplies a valid prediction rather than an abstention. The example addresses answers under a checker. It cannot establish a lower bound on the number of mathematical axiom systems.

## What changes with precision?

The following extension uses real-valued constant answers and the same target table. It is a direct interval argument on finitely many targets. Only the integer case at e=1 above was checked in Lean.

| Maximum error e | Fewest answers to cover | Optimal depth with that many | Optimal depth with any number |
|---|---:|---:|---:|
| 0 ≤ e < 1/2 | 4 | n+2 | n+2 |
| 1/2 ≤ e < 1 | 2 | n+1 | n+1 |
| 1 ≤ e < 3/2 | 2 | n+1 | 2 |
| 3/2 ≤ e < 2 | 2 | 1 | 1 |
| 2 ≤ e | 1 | 0 | 0 |

Two target values can share a constant iff their distance is at most 2e. Below 1/2 every distinct target must be separated, so the quiet path reads every flag. From 1/2 until 1, the pair ±1.5 works, and quiet must still be separated from every spike and right. From 1 until 3/2, the proof above holds verbatim. From 3/2 until 2, ask only right and use −0.5 for all other inputs. At 2, zero works everywhere.

**Ablations and costs.** If given a unit-cost question asking whether the right flag or any spike is active, two answers suffice with one query. Computing that question by reading the original flags costs up to n+1. Charge feature acquisition explicitly. For n=1 the speedup vanishes. If a third answer adds fixed deployment cost H in units of one read and nothing else changes, it wins on the worst-case total for m independent invocations iff m(n−1) > H. This does not predict average latency on a skewed workload. At precision below one this particular shortcut cannot safely merge the central cases.

For SAN, retain a candidate that adds no new covered rows if it cheaply resolves a region of ambiguity. Compare the full cost of routing, storing and executing the programs at each precision. A short depth in the index decoder says little about this cost.

## When can SAN safely keep just two?

Let V(a) be the set of inputs on which terminal program a satisfies the fixed checker. A terminal program may predict different things on different inputs. Give it fixed execution cost c(a). Discard programs with empty V(a) first. A chosen library L preserves feasibility for **every subproblem, every available set of binary questions and every worst-case budget** exactly when

    for every a, some b in L has V(a) ⊆ V(b) and c(b) ≤ c(a).

[SafePruning.lean](SafePruning.lean) proves both directions. The stronger constructive implication preserves the entire sequence of questions on each input. See [verification](SafePruning-verification.txt).

**Sufficiency.** Replace each leaf by its dominating representative. Every accepted input remains accepted. The observation trace is unchanged, including repeated tests, so any price computed from the trace is unchanged. Terminal cost cannot rise.

**Necessity.** For each a consider the subproblem V(a) with no permitted observations and budget c(a). Program a solves it. To maintain that guarantee, a retained program must solve the whole subproblem alone within budget. This uses the quantifier over all subproblems. A single known deployment with informative queries may allow further pruning.

For a finite catalog, merge answers with identical validity sets and prices. Under the dominance order, take one representative of each remaining maximal class. Every class is dominated by a maximal one because each strict improvement visits a different class in a finite list. The theorem makes this selection sufficient and forces every universally safe library to include a representative of each maximal class. With equal prices only inclusion-maximal validity sets matter. This argument for sufficiency of all maximal classes uses finiteness. The Lean file proves the general criterion and necessity for each maximal class directly.

**Why this resolves the example.** At equal costs V(C) is contained in the union of V(A) and V(B). Neither one contains V(C). Two answer types cover the entire domain, yet three maximal validity sets must be preserved for universal routing efficiency in this named library. This distinction does not involve the numerical labels, logarithms or the ambient physical dimension.

**What to implement next.** For each proposed deletion, have the adversary find an accepted input of the outgoing program that defeats each proposed single replacement at the same or lower cost. Store those inputs. On a specific problem a composite replacement may still be economical. Include its selector in the program, reprice it, and verify it against the full check. Recalculate support sets as tolerance changes. Keep low-impact alternatives dormant if testing is incomplete. Different meanings of success such as preserving uncertainty, causal interpretation or tail errors must enter the checker explicitly.

**Scope.** The theorem assumes a fixed nonnegative terminal price, trace-based observation costs and no shared installation or joint memory constraint. A shared setup fee must be accounted for at the portfolio level. The guarantee is preservation of acceptance and budget, not identical predictions unless the checker demands them. Treating an entire axiom system as a program would first require specifying its query access, proof checker and cost. No theorem here counts foundations of mathematics.

## Reproduction

All four Lean files are independent, use the prelude and were checked with Lean 4.37.1, single thread, warnings treated as errors. From this directory, run the following shell command for each file, substituting its name for FILE.

```sh
nohup lean -j1 -DwarningAsError=true FILE.lean >FILE.log 2>&1
```

Each verification log records the file digest and axiom dependencies. None of the listed results depends on an admitted proof or classical choice. The table for general real error and the interpretation for SAN are mathematical analysis outside Lean. There were no fitted or simulated data, performance benchmarks or changes to the API.
