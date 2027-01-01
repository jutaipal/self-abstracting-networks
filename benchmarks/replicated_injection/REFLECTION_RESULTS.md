# Independent confirmation after the sibling's robust screen

The [sibling at 0b7a194e](https://github.com/jutaipal/self-abstracting-networks/tree/0b7a194eb8fcb4f48926eaafa1933165780c72cd/san/lang) appeared during the run. Its simulator explicitly balances directions. It scores clean test means, unlike the noisy test in the first experiment. The two scoreboards are not interchangeable.

| Eight-task regime | Native robust | Split, clipped check | Split, raw check | Energy, clipped check |
|---|---:|---:|---:|---:|
| Original five 0.35× seeds | 0/5 | 4/5 | 4/5 | 4/5 |
| Fresh 0.35× Gaussian | 13/48 | 43/48 | 44/48 | 44/48 |
| Fresh 0.35× 5% outliers | 8/48 | 26/48 | 0/48 | 0/48 |
| Fresh 0.35× unequal variance | 47/48 | 46/48 | 7/48 | 14/48 |
| Fresh 0.35× combined | 46/48 | 45/48 | 1/48 | 0/48 |
| Fresh 0.6× combined | 48/48 | 48/48 | 11/48 | 18/48 |

Counts require both correct IDs and no extras. On fresh Gaussian panels the paired difference of clipped split versus native was +62.5 percentage points (95% bootstrap interval +47.9 to +75.0). Clean MSE fell from .0128 to .0052. On combined noise the native fit was better, .0040 versus .0053 at 0.35×. Preserve both hypotheses. The comparison changes first-stage refitting, stopping and confirmation. It cannot assign all the gain to admission alone.

## Falsifier with a perfectly flat conditional mean

The native and split/clipped methods activated on 0/128 outlier and 0/128 combined symmetric nulls. The energy/clipped variant activated on two and one respectively. Under the deliberately asymmetric zero-mean counterexample, both robust methods activated on **32/32** panels. The split/raw method activated on none, although its fitted intercept still made nonzero error. Its poor performance under symmetric outliers prevents a blanket recommendation.

Here the conditional response is typically −sign(x0), interrupted by rare large positive compensations in the same coordinate system. Its conditional mean is zero. Robust loss or clipping suppresses exactly the observations needed to estimate the mean. Conditional sign symmetry in the [reflection proof](REFLECTION_PROTOCOL.md) fails. This is a genuine association with distribution shape, so calling it a false discovery is appropriate specifically for the **mean** estimand. A null consisting solely of independent Gaussian labels would miss this risk.

The native solver also estimates validation weights from validation labels. Its score is an adaptive validation criterion, not a completely frozen validation likelihood. The test data remain untouched. In the alternative, both the training weights and cap are fixed before confirmation. An asymmetry-aware mean test robust to very rare unbounded compensations would need a tail assumption, an externally justified bound, or more data. The scripts leave the sibling code unchanged.
