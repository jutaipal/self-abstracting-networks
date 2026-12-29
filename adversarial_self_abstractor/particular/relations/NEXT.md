# Suggested Gemini assignment

In jutaipal/autoseed_graph, start from adversarial-music-abstractor on a new research branch. Test whether higher musical structure is carried by transformations between recurring phrases. Read the relations and exchange reports on self-abstracting-networks, branch particular-algorithm-objective, under adversarial_self_abstractor/particular.

Use the same documented public-domain quartet scores. Split by work before fitting. Match real and generated windows for metre, mode, length, phrase position, initial interval and bar numbering. Run a nuisance-only critic first. Use fresh works for final confirmation or label the result exploratory.

Discover candidate spans and links without giving the learner fixed return positions. Keep motif identity, onset, duration, transposition, rhythmic change, match uncertainty and unmatched detail. Compare the existing grammar, identity-only pooling, one best link, calibrated alternative links and a raw joint critic. Include an oracle-link synthetic control.

Construct controls that preserve local patterns but disrupt their relationships. Learn one interpretable rule from a critic's residual. Let the rule revise earlier matches. Score and sample from the same normalised model. Compare against a matched-cost flat baseline.

Report net bits saved per work including rule costs, fresh critic performance, lost capabilities, nulls and failures. Commit seeds, splits and results. Start small.

## Decision criteria

Use existing frozen splits as diagnostics. Once a score has influenced the next experiment, reserve new independent works for final confirmation. If unavailable, use nested work-level folds and identify prior exposure. No performance claims based on genuinely independent tests unless there is an untouched panel.

1. First reproduce the [two-level calibration](README.md). Add a raw-input task where motif boundaries and candidate parents are withheld. Compare truth supplied, candidate sets including truth, and independently detected candidates. Measure the first stage at which the true parent disappears. Under the relation-free null rerun the whole search including segmentation.
2. Compare equal-budget methods using the same candidate pools. Derive alternative-link probabilities from discovery evidence. Marginalise or encode the links, and check robustness to incorrect priors. Do not count the same evidence both as a matching prior and as the residual likelihood. Compare a new relation, a change to the lower matches and their joint update.
3. Real-score test statistics should include work-level predictive length, worst-group changes, harmonic and temporal residuals, a new full-view critic, support for detected links and the number of independent works. Preserve older capabilities and count detector, alignment and search costs. Keep novelty and generalisation claims for separate evaluation.
