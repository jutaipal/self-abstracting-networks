# When does feature-first search cross a cutoff?

29 December 2026 · [Parent objective](../MISSION.md) · [Compression and search](../compression/README.md)

## Intent

Map the achievable tradeoffs for one system before asking which search policy wins. Keep the identity of each candidate, its fully charged description length and its entire error vector. A size budget, a penalty on that size, a penalty on parameter magnitude and a restriction on allowed moves are four different interventions. Isolate each. A useful size may be invisible even to an ideal optimiser of the wrong objective.

For each nonempty subset J of prespecified performance requirements, find the smallest bit length of a single model satisfying all requirements in J. Reoptimise after excluding a mechanism and record the extra bits required, or infeasibility. Draw no inference of necessity from failure to find a replacement. Compare local nondominance under declared edits with global nondominance. Test how grouping edits changes reachability without changing deployable models.

## Initial falsification tests

1. Enumerate an interpretable finite language on a common context and a rare interaction (120:1). Include a noisy short proxy. Score mean error, rare error, catastrophe probability and severity. Predict that a constrained optimum can be invisible for every nonnegative linear price on size. Test whether the proxy improves mean error but introduces extreme errors. Declare the encoding and check sensitivity to changing it.
2. Give a search the exact target interaction size. Compare its success at four joint proposals against a structural feature screen on the same inputs, an uninformative screen, misleading structure and an exhaustive direct reference. Expect enrichment to help only when the screen carries information about the target. Count screening work. Keep model limits, deployment weights and the number of evaluated joint proposals separate.
3. In a fully representable smooth model, separate a penalty that excludes the target from one that merely traps small initialisations. Compare direct fitting of the composite feature with factorised training, different starts and temporary reweighting. Evaluate all final fits at natural frequency. A supplied composite feature is an oracle control.

Use exact population calculations where possible. Separate a failed search from a proven impossibility within the declared language. Use an independent calculation to challenge the results and retain counterexamples. Make no priority claim. Only consider a broader architecture trial after these controls show which hypotheses survive.
