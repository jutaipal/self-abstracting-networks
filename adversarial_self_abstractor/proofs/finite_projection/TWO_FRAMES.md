# When do two frames suffice?

Jussi Taipale's working hypothesis, 31 December 2026. This is a proposed explanation for the practical value of a pair of representations. Its generality is open.

A calculation that would exhaust our time, precision or memory in one representation may be cheap in another. The interesting possibility is that two representations can cover each other's expensive regions throughout a scientifically relevant family of tasks. An error tolerance and a resource limit give “practically infinite” a testable meaning.

## Research question

Fix the task family, permitted observations, error metric, tolerance and budget before selecting frames. A frame consists of a representation and a procedure that can actually find, execute and check an answer. Count the cost of acquiring a frame, routing, conversion, search, precision and independent checking. State the number of tasks over which shared costs are amortised. A failure to find a cheap answer with one search policy does not establish that every policy in that representation fails.

The candidate pair is an explicit mathematical description and an executable computational graph. For SAN, the graph may include a learned residual. Specify the primitives and allowed compositions of both frames. A universal interpreter with a hidden library can conceal arbitrarily many extra frames.

## What would settle it?

1. Show that each frame alone fails somewhere and that the pair covers the specified family. Show how the system can choose or combine them from information available at decision time.
2. Compare with a single adaptive language and with an extra specialist after charging all costs. Preserve examples that require the specialist or new observations.
3. Separate coverage from efficiency. Meeting every target with two frames still allows a third to save time or improve accuracy.

The [finite projector](PairedProjector.lean) proves a representation and replay result. The [neural balance argument](https://github.com/jutaipal/self-abstracting-networks/blob/14e40c979f9e3e9309cca475dde18c2d0fe56698/adversarial_self_abstractor/proofs/NeuralMathOptimalBalanceTheory.lean) considers variance reduction. Neither establishes coverage under a resource bound. In particular, the same finite information can be encoded in two ways and remain insufficient for both.

## A finite criterion for choosing a frame

Given a fixed finite task list and tolerance, let a(x) and b(x) be the work for two fixed solvers to obtain a checked answer on task x. Encode failure above every budget considered. Let B be the work remaining after paying for information, routing and shared setup. The observation s(x) is all the router can see. A router selects one solver before running it.

[TwoFrames.lean](TwoFrames.lean) proves that a successful deterministic router exists **if and only if**

    for every x,y with s(x) = s(y), min(a(x), b(y)) ≤ B.

The diagonal x = y tests whether one solver works on each task. The cross terms are decisive. If A fails on x, every task indistinguishable from x must be solvable by B's solver. Otherwise a single choice for that observation must fail somewhere. For sufficiency, select the second solver exactly when the first exceeds the budget somewhere in that observation class. The proof constructs this router from a complete finite cost table. A learned approximation to that table needs independent evaluation.

A new observation suffices precisely when it separates every conflicting pair. Charge its price first and recompute the conflicts at the reduced budget. No query that merely helps routing can resolve a shared failure on the same task. If the query changes what the solvers know, recompute their costs too.

When selecting is expensive, interleave two resumable procedures in equal work quanta and stop at the first verified solution. This costs at most twice the faster solver's work in the unit-step model, even if the other never succeeds within budget. If two cases look identical up to success and each requires B units exclusively from the opposite solver, the common schedule before success must reserve B units for each to guarantee both cases. The Lean inequalities check the allocation arithmetic. Verification must be sound and charged. Storage, switching costs and correlated verification errors need separate budgets. Nothing here selects two as an optimal universal count.

## A finite example and a way to falsify the claim

Take n pairs of Boolean variables. Require at least one true variable in every pair. An AND of ORs (CNF) takes n clauses. An OR of ANDs (DNF) needs at least 2^n terms. Each of the 2^n assignments with exactly one true variable per pair must be covered. A term covering two such assignments would also cover one where a differing pair is all false. The dual function, requiring at least one pair with both variables true, reverses the costs by negating inputs and output. For this family the two frames cover each other's exponential regions.

Now demand odd parity on n bits. Every satisfying term must fix every bit because a single flip changes the answer. Hence DNF needs at least 2^(n−1) terms. Applying the same argument to even parity gives the identical lower bound for CNF. A chain of n−1 binary XOR gates suffices. This remains true for Boolean predictions with uniform error below one half. This pencil-and-paper example concerns two restricted representation languages. It illustrates the hypothesis and its boundary. It does not establish that SAN's math/graph pair has these costs.

## What to ask of SAN

Record cases where one solver is affordable and the other expensive, cases where both are expensive, and cases where the director chooses the wrong one. Audit shared failures for a missing primitive or a missing observation. A third frame earns its cost if it cheaply resolves enough shared failures or saves enough work on existing successes. Preserve rare, high-consequence cases separately from mean performance.

[Verification](TwoFrames-verification.txt) covers five statements in Lean 4.37.1. Run `nohup lean -j1 -DwarningAsError=true TwoFrames.lean` in this directory. No runtime changes or benchmarks.
