# What can urHASA translate before it knows the correspondence?

**A compound operation can have a unique translation even when its ingredients do not.** Imagine two clocks with four positions. We know that each primitive moves one position, but the clocks may count in opposite directions. Either one step or three steps of the second clock could implement a step of the first. A half-turn is always a half-turn. urHASA can expose the half-turn now and wait for evidence before committing to a direction.

[Correspondence](Correspondence.lean) · [Experiments](Experiments.lean) · [Cost](Cost.lean) · [Maximal common language](Core.lean) · [Lean audit](verification.txt) · [Exhaustive checks](check.py) · [Results](results/summary.json)

This follow-up to the [urHASA writer](../README.md) studies the missing alignment. It leaves the production solver unchanged. Related work in SAN covers [composition and decomposition under aligned primitives](https://github.com/jutaipal/self-abstracting-networks/tree/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality) and [empirical correspondence between two APIs](https://github.com/jutaipal/self-abstracting-networks/tree/157465bc8e2277af4a72f0cb3d3177259aaaa9b8/benchmarks/urhasa/sc_hasa).

## What is supplied and what is inferred

[Online experiment design](Online.lean) proves a first-crossing inequality, a shared expenditure bound and expected coverage optimality. See the [assumptions, oracle and control tests](../online/README.md).

[Calibrating the noise allowance](Calibration.lean) and [choosing whether to repeat](RepeatChoice.lean) cover historical replicate pairs and priced probes. See the [sampling assumptions and tests](../calibration/README.md).

The [noisy observation extension](../noise/README.md) treats incomplete tables, bounded false answers, per-expression error and optimal adaptive acquisition. [Uncertain](Uncertain.lean), [NoisePlan](NoisePlan.lean) and [Repeat](Repeat.lean) have a [separate Lean audit](noise_audit.txt).

The follow-up [finite implementation and nested tests](../discovery/README.md) now infer the candidate maps and the common fragment from local observation tables through `UrHASA.discover`. The historical proofs and five-symbol checks below predate that implementation.

Let $A,B$ be single-sorted languages with executable, total, finite-arity operations on carriers $X,Y$. A carrier is the set of possible values. Different languages can have different primitives. Let $T(A)$ include every finite term operation built from the primitives of $A$, projections and substitution. Equality is exact equality of operations. This is a result about interpretations of languages, with no claim that two unrestricted deductive theories have identical theorems.

A candidate correspondence is a bijection $p:X\to Y$. Its action on operations is

$$
p_* f(y_1,\ldots,y_n)=p\big(f(p^{-1}y_1,\ldots,p^{-1}y_n)\big).
$$

A two-way translator exists for this correspondence exactly when $p_*T(A)=T(B)$. It suffices to express every transported primitive by a term in the other language, in both directions. Substitution then handles every finite nesting. This is [bridge_iff](Correspondence.lean). It says nothing about how quickly the writer will find a term.

The data $D$ contain observed pairs $p(x)=y$. Retain **all** compatible bridges. The identification results require at least one. An empty set reports inconsistency with the model. Exhausting a bounded search is insufficient to establish emptiness.

## 1. The largest language supported by the evidence

Let $G_D$ contain every relabelling $g:X\to X$ that preserves $T(A)$ as a set and fixes each observed source point. For a single compatible $p$, the full set of compatible maps is $p\circ G_D$. An element of $G_D$ can exchange two distinct operations.

The maximal uniformly translatable fragment is

$$
C_D=\{f\in T(A):g_* f=f\ \text{for every }g\in G_D\}.
$$

The proof has two parts. First, all compatible $p$ give the same target operation for $f$ precisely when all surviving $g$ fix $f$. Second, substitution commutes with transport, so the fixed operations themselves form a language closed under arbitrary finite nesting. Any collection of uniformly translatable primitives generates a sublanguage of $C_D$. See [core_iff, core_closed and core_greatest](Core.lean).

This exposes a limitation of translating only from the leaves upwards. If a primitive is ambiguous, first rejecting all expressions containing it loses the half-turn in the clock example. An outer loop can instead compute the semantics of the larger source term, test invariance there, and emit a single target expression for the whole term. The source term must be checked without assuming the ambiguous subterms were translated correctly.

The full writer is identified exactly when every surviving relabelling preserves each primitive individually. Equivalently $G_D\subseteq\mathrm{Aut}(A)$. That can happen while many value correspondences survive. [same_reverse](Correspondence.lean) proves that forward agreement also settles the reverse translation for these bridges. This is uniqueness of **operation semantics**. Several programs can still implement the same operation.

**Effect of self-abstraction.** Adding names for derived terms while retaining the original operations leaves $T(A)$, $C_D$ and every sufficient experiment batch unchanged. See [Extension.core](Core.lean) and [Extension.evidence](Cost.lean). The shorter vocabulary can lower implementation cost or change search reachability. It offers no additional evidence about an ambiguous convention. New compatible observations can only enlarge $C_D$. Discarding primitives or observing an additional quantity changes the problem.

## 2. Which experiments must be done?

An experiment at $x$ reveals the exact value of $p(x)$ at a known, nonnegative integer cost $c_x$ independent of the answer. For each $g\in G_D$ that changes at least one primitive, consider its support $\{x:g(x)\ne x\}$. A batch is sufficient exactly when it meets every such support. The minimum acquisition cost is the weighted hitting-set optimum

$$
Q^*=\min_S \left\{\sum_{x\in S} c_x:
 S\cap\mathrm{supp}(g)\ne\varnothing
 \quad\forall g\in G_D\setminus \mathrm{Aut}(A)\right\}.
$$

The Lean statements use finite lists, including repeated queries. Nonnegative costs allow duplicates to be removed. For an infinite carrier there may be no finite solution. For certain restricted sets of available experiments a solution may also be impossible.

**Why an adaptive choice cannot improve this bound here.** Follow any successful policy along one feasible answer path $p$. If a rule-changing $g$ avoided all queried points, $p\circ g$ would have given that same transcript but required a different writer. Thus every feasible path is itself a globally sufficient batch. The converse simply runs a sufficient batch in a fixed order. The proof permits any finite decision tree and does not require a distribution over $p$. See [adaptive_iff_batch and hitting_iff](Experiments.lean).

This result depends on closure of the candidate family under the remaining relabellings. A curated subset, a prior that rules some maps out, noisy measurements, query-dependent information, answer-dependent prices or a different objective may require a different argument. An additional prior can even make adaptive experiments strictly better.

## 3. What if the writer is expensive?

Suppose each available pair of writers $w$ has a fixed implementation cost $L(w)$ and fixed operation semantics, and prices are in the same additive units as experiments. Choose the writer after seeing the answers. For finite, feasible instances the optimal worst-case bill is

$$
B^*=Q^*+\max_{p\text{ compatible}}\min_{w\text{ implements }p}L(w).
$$

The lower bound applies on every path. A cheapest batch works simultaneously for every case, then a cheapest implementing writer works for the entire resulting answer class. [paid_iff](Cost.lean) states feasibility at any bound even without assuming finite carriers or a maximum. If any surviving case lacks an affordable implementation, a guaranteed budget can fail even though semantic translation is possible.

The catalogue can represent joint coding of definitions and calls. Search time, experiment duration, and bits may be combined only after specifying a common price. The theorem gives no fast algorithm for computing the optimum. A cheap writer can decide a preference among hypotheses but cannot establish which hypothesis is true.

## 4. Independent checks and a failure of the unrestricted conjecture

[All cases](results/cases.tsv) and [examples](results/summary.json) can be regenerated with [check.py](check.py).

* **Exhaustive unary check.** All $27^2=729$ ordered pairs of one-operation tables on three values, six bijections each. Of these pairs, 131 admitted a bridge. For each compatible pair we formed every feasible partial correspondence by restricting the maps to each subset, grouping equal answers. Unit costs and costs $(1,3,2)$ gave 2,572 cases. The independent decision-tree search, direct batch search and support criterion agreed throughout. The additive bill agreed in every case, as did direct intersections versus the fixed operations and closure under composition. In 92 cases several maps survived but the translator was already determined. Cases include repeated cost settings and are dependent.
* **Four positions.** For opposite 4-cycles there are eight compatible bijections and two possible generator translations. Only identity and half-turn are uniformly known among the unary powers. Re-running urHASA separately for every alignment gave two different generator terms but the same half-turn term in all eight cases. Restricting the source to that operation alone loses full reversibility. The writer correctly declined the reverse single-step rule.
* **Five symbols.** Opposite 3-cycles with two unused fixed positions have 12 correspondences and two writer meanings. Two well-chosen observations identify the writer. Three are necessary for the complete correspondence. Under the hidden identity convention, revealing $0\mapsto0,1\mapsto1$ left two indistinguishable maps. Both produced identical urHASA programs and passed 160 nested input checks. The toy bill of eight uses two queries and six bits for two unary words, encoding $k$ calls as $k$ ones and a zero. The actual urHASA codec uses seven bits per direction for this example.
* **Adaptive counterexample.** On six symbols take the full cycle and an adjacent transposition. They generate every permutation. Impose an extra restriction allowing only four maps, encoded by three bits swapping disjoint pairs. The permitted patterns are 000, 010, 100, 101. All four induce different writers. Observe the first bit, then the second if it was zero or the third if it was one. Two queries suffice adaptively. A fixed batch needs all three bits because each bit can vary alone. This restricted family is outside the theorem.

These checks are exhaustive within their stated finite designs. They involve no statistical learning, inferential p-values, biological measurements or sequence prediction. The proofs concern the mathematical model. The executable cross-checks do not constitute a Lean verification of the Python implementation.

## Reproduction and next test

From the research branch root, with Lean 4.16.0 on PATH or its absolute path in LEAN, Python 3.12 and NumPy available, run

~~~bash
nohup bash benchmarks/urhasa/theory/verify.sh > lean-audit.log 2>&1
nohup python3 -m benchmarks.urhasa.theory.check /tmp/urhasa-check > theory-check.log 2>&1
cmp benchmarks/urhasa/theory/results/cases.tsv /tmp/urhasa-check/cases.tsv
cmp benchmarks/urhasa/theory/results/summary.json /tmp/urhasa-check/summary.json
~~~

The four files pass with warnings as errors. [Audit](verification.txt) lists the dependencies of 43 public results. No admitted proofs or additional axioms were used. Two runs under different Python hash seeds matched byte for byte.

**Goal.** Translate identifiable compound expressions before identifying their primitives. **Where this stops.** The supplied compiler still expects a carrier alignment. The pilot enumerates small bijections outside it. **Clues.** A common half-turn survived every candidate map. **Likely unlock.** Represent the remaining symmetries compactly and issue a counterexample pair when a larger term remains ambiguous. **Smallest discriminating experiment.** Hide orientation in unseen expression trees on cycles of orders 4, 6 and 8. Compare an all-or-nothing primitive writer, a guessed mapping and a writer that checks whole terms before descending. Score correct coverage, false emissions, queries, search and code cost separately. Use a hidden evaluator and include inconsistent anchor pairs.
