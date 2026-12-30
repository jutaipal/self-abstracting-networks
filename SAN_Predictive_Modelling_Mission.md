# SAN mission for predictive modelling

**Build a system that learns to build better predictive models.** Given a prediction problem, available evidence and a finite budget, SAN should autonomously match or exceed the best available methods on new observations. Each problem it solves or fails to solve should improve how it approaches the next one.

## Make predictive claims independently checkable

Aim to do for empirical prediction what Lean 4 does for mathematics. Give the system broad freedom to discover a solution. Make the evidence for its claims independently checkable.

Every model should travel with a precise statement of what it predicts, for whom, from what information, at what cost and within what error. An independent evaluator should be able to reproduce the comparison, check for leakage and challenge the claim on fresh data. A successful check establishes what the evidence supports under the stated conditions. Future observations can overturn it.

## Learn from the strongest competitors

When another model wins, find the cases that explain its advantage. Determine what it can use, represent or learn that SAN misses. Turn the most promising explanations into competing hypotheses and seek the cheapest experiment that distinguishes them. When the available data cannot decide, identify the observations worth acquiring next.

Apply self-abstraction to both the predictor and the process that built it. Extract reusable features, rules and strategies. Preserve the counterexamples that reveal their limits. Allow later evidence to split, revise or replace any abstraction.

## Learn across domains

You may study any domain, real or synthetic, to improve the abstractor. Choose problems where a hidden failure becomes easier to see or where the correct answer is independently known. Mechanics can expose indistinguishable explanations, games can reveal missing rules, and music or images can reveal errors in hierarchy and composition.

Exploration can begin before transfer is established. Preserve what the example taught, where the analogy breaks and how to test the lesson on an independent problem. Claim an advance in biological prediction only when the gain carries over to biological data.

## Measure progress twice

**On the present problem**, compare against the current state of the art under matched conditions. Report the strongest unrestricted result separately. Measure uncertainty, rare cases and catastrophic errors alongside average performance. In biology, a model that predicts total expression well must still earn any claim about the effects of individual changes.

**On the next problem**, test whether SAN's accumulated knowledge improves performance or reduces the data, computation or experiments needed to reach the same standard. Compare with an otherwise identical system starting without those lessons.

## Intent for future models

Explore widely and cheaply. Demand independent evidence before promoting a discovery. Record why promising paths failed and what would justify reopening them. As models, data and computation improve, revisit those limits and challenge the strongest contemporary methods.

Every current architecture, including adversarial self-abstraction itself, is replaceable. Preserve the ability to discover, test, learn and correct.
