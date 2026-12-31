# When should a graph writer stop learning its language?

31 December 2026. CPU pilot on branch `sgl-recursion-cost-pilot`. Parent [graph programming proposal](../GRAPH_PROGRAM_SYNTHESIS.md). The requested `hasa-graphlang@92a5ab0d` was unavailable from the SAN remote. Start from [357766bc](https://github.com/jutaipal/self-abstracting-networks/commit/357766bc3439126253da78ad32c8b9105218819c) and use the actual frozen [RC1 director](https://github.com/jutaipal/self-abstracting-networks/blob/6f0118bfa752ffbda6957c86f52aaa635c2d7545/san/hasa/director.py). Keep production code unchanged.

## Decision before transfer scoring

Use the best verified solution count at the same per-task field-work cap, then the lowest all-in field work at equal success. Also report CPU separately, failures, abstentions, syntax recovery, and amortization. Require zero errors within 1e-8 on the independent 32-graph evaluation to count a synthetic solve. A single error above 2 is catastrophic. The [frozen file](plan/frozen.json) records tasks and fitted choices. No estimates from transfer scoring informed the frozen model.

Expect short learned calls to help deep compositions and possibly hurt unfamiliar structures. Rewriting a successful graph should compress the representation without changing what was found. Replaying the learned ordering with only atoms must give identical results. If so, attribute the benefit to the ordering induced by the language. Test whether a source-bigram prior alone matches it. The controller must repay its counterfactual training cost before recommending a further level.

## Scope

Small typed language of unary field paths, one-pass or repeated union, and a supplied weighted readout. Vary the alphabet, its order and the use of a learned controller. No neural training, GPU speed claim or inference about universal graph programming. Use the earlier G11 and G12 tasks as separate diagnostic challenges. On G12 compare a one-pass rival with recurrence under the same data, with and without one distinguishing query. Include a capped target with the same observations. G11 tests a known missing operation. PWM500, GAME, arbitrary graphs and non-symbolic post-hoc extraction are deferred.
