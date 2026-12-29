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

## Injection test, added before running the pilot

Treat an injected proposal as an extra move to an already expressible model. Keep a separate ledger for a change of decoder. Charge screening and rejected proposals. Compare a four-candidate shortlist plus uniform fallback with a blind search of the known size. Use 56 possible triples of eight inputs, 12 score units in total, and screening fees of 0, 4 and 8 units. These are sensitivity settings. Also charge the actual 70 fourth-moment queries separately. A context-specific hint can add information that the model size does not supply.

For a finite-data stress test, generate 256 paired replicates from 291001 through 291256. Compare 12 and 48 rare labelled discovery examples with independent Gaussian noise of standard deviation 2. Rank the four triples inside a four-variable set suggested by an input-only fourth moment from 512 separate examples. Use 32 fresh labelled examples for confirmation. Compare to blind 12, blind four and all 56, and to ranking the remaining proposals after injection. Use a matched label permutation null and the exact deployment distribution for evaluation. Freeze the policy before comparing conditions. Expect an aligned hint to help under some price assumptions, a wrong hint to hurt and a direct solver to be competitive. Test whether the extra unlabeled work is actually repaid.
