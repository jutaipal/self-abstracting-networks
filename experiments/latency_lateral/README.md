# Do slow neurons, wiring cost or lateral connections favour shared rules?

Exploratory toy pilots, 2026-12-23. Base: `main` at `de80cde`. **Most of the results are negative.** Track 2 (PWM500 sequence data) has not been run.

## Task

Predict the output for unseen pairs of items. Items belong to hidden groups and the output depends only on the group pair, so generalising requires pooling items. The network has a wide direct route and a longer route through a shared bottleneck. Units are leaky, so signals take time. Error is MSE against noiseless targets, and guessing the mean gives about 1. A private-effects task has nothing to share. A permuted-table task has nothing to generalise.

## Findings

| Question | Result | Status |
|---|---|---|
| Does latency pressure alone favour shared rules? | No. Error at training loss .2 rose .567 to .589 without wiring cost and .397 to .428 with it (worse in 15/16 seeds each) | **Negative** |
| Does wiring cost help? | Yes. .567 to .397, 16/16 seeds | Positive in this toy; an ordinary L1 penalty |
| Does latency help if the shared route arrives first? | At matched training loss with wiring cost, .397 to .311 (15/16). By the end of training no detectable gain, .144 vs .133, p=.71 | Conditional |
| Do weak lateral links (fixed or trained by backprop) help? | None of five types with wiring cost. Without it, inhibition gave .589 to .574 under latency | **Mostly negative** |
| Do weak Hebbian links beat the same links wired to the wrong partners? (primary, two contrasts) | No. .635 vs .642 without wiring cost (Holm p=.27) and .482 vs .487 with it (p=.29) | **Negative** |
| Do strong Hebbian links (alpha .9)? (secondary) | Without wiring cost, yes at training loss .1: .441 vs .523 shuffled (15/16), .495 with none. With wiring cost, no: .344 vs .352 shuffled, .339 with none | Conditional, needs replication |

The strong Hebbian gain is not evidence of a special mechanism for abstraction:

- It appeared on the private task too, which has no groups (.188 vs .212 shuffled at training loss .2, 8/8 seeds).
- By the end of training it was not distinguishable from shuffled links (.557 vs .593, p=.12) or uniform excitation (.563).
- Wiring cost alone did better (.339) than strong Hebbian links alone (.441) at training loss .1.
- It did raise the between-group share of direct-route tuning, .729 vs .621 shuffled (16/16), so the links did pull units towards group tuning.

Weak Hebbian links also showed a small secondary gain without wiring cost at training loss .1 (.478 vs .496 shuffled, BH-adjusted p=.034), but not at the prespecified .2 or with wiring cost.

Permuted tables gave no generalisation in any arm (error 1.5 or more at training loss .2). Same-seed repeats were identical.

## Interpretation (not demonstrated)

Slowness favours whichever route is quickest, and that can be a lookup table. In these pilots pressure to use few connections mattered more than speed or lateral wiring. Hebbian links may act mainly as a smoother that substitutes for a missing wiring cost.

## Limits

- One small task family. The shared route is longer than the direct one by construction.
- Lambda was chosen on three development seeds from two values, not tuned per arm.
- The Hebbian protocol was committed before its runs. The first pilot had no written protocol, and its finer measurement was added after the coarse results.
- In the first pilot, use `fine_contrasts_*.tsv`. The coarse `test20` columns were sampled every 20 steps and exaggerated small lateral effects.
- Final errors are not matched on training loss.
- Shuffled links match total weight without wiring cost, but with it the realised row sums drift apart (`latsum_h`), most for the anti-Hebbian arm.
- Private and permuted tasks have 8 seeds, so the smallest possible p is .008.
- The strength sweep in the first pilot has no random-link control at .1 or .9.
- With wiring cost most permuted runs never reached training loss .1, so those means cover few seeds.

## Contents

- `gradient_laterals/`: latency, wiring, and fixed or backprop-trained lateral links (`run.sh`, about 35 min on 2 cores).
- `hebbian/`: [protocol](hebbian/PROTOCOL.md), code, `results/` (`run.sh`, about 18 min). `results/contrasts.tsv` holds all contrasts, including nulls.

Python 3.13, torch, numpy, pandas. Code and analysis by Claude Opus 5.6, directed by the user prompts logged in the `prompts` branch.
