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
