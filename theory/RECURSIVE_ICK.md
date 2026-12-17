# Recursive counterexample memory: revise the conditioning, not just the boundary

Follow-up to REVERSIBLE_GUARDRAILS.md. The previous BoundaryEdits.lean module passed CI at 1909a44. New experiment [recursive_ick](experiments/recursive_ick/README.md) isolates repeated counterexample handling from feature discovery itself.

## The key distinction

A challenge is a statement about an old feature **conditional on a particular collection of other known computations**. With a partially fitted nuisance h, the conditional contrast may be delta+b*m; after accounting for h it becomes delta. Its sign, significance and practical importance may change in either direction. In particular, delta=-b*m gives exact cancellation until h is learned. A valid test of the first estimand cannot certify the second. This is an omitted-variable effect, not a new statistical principle.

Do not permanently label variants as belonging to a general feature, or permanently blacklist a failed split. Store a proposal together with its feature definitions, current conditioning graph, evidence IDs, uncertainty, effect-size tolerance, objective and outcome. Distinguish (i) active supported correction, (ii) evidence of practical equivalence, and (iii) unresolved or stale correction. On changed conditioning, a previous decision may require revalidation; make it dormant or provisionally shrunk, not erased. Choosing dormancy can harm prediction when an old valid weak effect is not yet reconfirmed; compare to continuing provisional active fits.

## Noise-resistant edit certificates

Let a fixed conditional effect be theta and let simultaneous confidence intervals for its magnitude cover |theta| at every planned look. Accept a meaningful split only if the lower bound exceeds a prespecified practical margin e; confirm a merge only if the upper bound is below e. Under the simultaneous coverage event and fixed estimand, both types of certificate cannot occur: one implies |theta|>e, the other |theta|<e. Thus no confidence-certified contradictory split/merge decisions are possible at that fixed target on the coverage event. This does not exclude tentative changes, changes in the estimand, changes in model class or different margins. Choosing e sacrifices sensitivity to effects below e; set it based on conditional predictive costs and evidence rather than using a universal biological amplitude. In particular, a small global contribution can be important in a rare context.

The usual Gaussian union bound across a fixed finite set of candidates and looks supplies one possible simultaneous coverage event without requiring test independence. Adaptive discovery and unknown nuisance models need conditional validity, fresh data, or appropriate adaptive inference. Reusing a previously tested observation does not buy a new error budget. A cache of identical queries is computationally idempotent, not by itself a statistical correction. With unchanged states, evidence and objective, strict deterministic descent also forbids an exact reversal (and a closed cycle of strictly decreasing objective values); this does not guarantee a good solution or address equivalent graphs with different identifiers. Canonicalize equivalent states where possible.

## Fresh executed benchmark

360 condition-seed datasets, three stages, twelve evidence batches, ten methods, 10,800 stage-end records. Seed IDs 80400–80459 per condition. Known base rule, supplied variant vocabulary and nuisance-revelation order; exact Gaussian sufficient statistics, not raw neural training. Main prevalence exponent 1.3, six true edits, final population excess risk:

| method | true active | false active | excess risk | total net changes |
|---|---:|---:|---:|---:|
| frozen |0|0|.527462|0|
| irreversible additions |6|16.883|.001126|22.883|
| uncorrected reclassification |6|.933|.000654|44.767|
| permanent blacklist |3.983|0|.142701|35.55|
| corrected reclassification |6|0|.000405|40.8|
| equivalence hysteresis + context ledger |6|0|.000405|40.267|
| context revalidation |6|0|.000405|40.667|
| practical margin + revalidation |6|0|.000405|24|
| joint continuous shrinkage |—|—|.001441|—|

At exponent 2, clean original boundaries, hysteresis retains 4.55 stale active edits on average at the final stage because evidence for equivalence is insufficient. Context revalidation has zero active false edits; margin revalidation also zero, with 14.8 net changes vs 38.03 for nonmargin revalidation. In exponent 2 true-edit case margin revalidation recovers 5.867/6 and has .000934 risk versus 6/6 and .000375 for revalidation without the practical threshold. This is a stability/sensitivity trade-off, not uniform improvement. A final-state count compares to planted full conditional effects; earlier apparent deviations are real stage-specific contrasts, not necessarily false statistical discoveries. Earlier edits can be useful temporary predictors. Identical-query cache cuts intentionally triplicated proposals from 864 to 288 evaluations without changing decisions; no demonstrated prediction or oscillation advantage attributable to caching alone. Total changes mix useful and unnecessary modifications. Main hysteresis reduces total changes slightly but does not uniformly reduce within-stage net changes. Do not call all changes flip-flops.

[EditLedger.lean](SelfAbstraction/EditLedger.lean) formalizes elementary certificate incompatibility, conditioning identity and strict-descent reversal; CI determines status. Next replace supplied variant and reveal order with learned overlapping continuous feature boundaries, evaluate actual repeated graph restructuring and compare provisional shrinkage, conditional revalidation and uncertainty-aware thresholds on a realistic sequence problem. No superiority over all statistical or neural methods claimed.
