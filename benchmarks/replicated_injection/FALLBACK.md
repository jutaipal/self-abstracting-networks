# A safety check needs a safe fallback

Exploratory analysis of the [locked PWM500 study](PWM_RESULTS.md), after results were known. This is a deterministic replay of alternative decisions on the **same** ten panels. It adds no independent evidence of generalisation.

## Why a veto can increase loss

Let the validation outcome be identically zero, the frozen prediction alternate between +1 and −1, and the change cancel that prediction. The true improvement is one unit per row. Permuting rows of the outcome leaves it unchanged. Any upper-tail permutation test counting ties against the alternative gives $p=1$. Gating **all** changes on response association therefore keeps a harmful prediction. An independent comparison of paired losses has a different target. The test in [fallback.py](fallback.py) reproduces this with the actual gate on 20 rows.

A second problem affects interpretation. If the true effect has an equiprobable sign, the uninformed constant guess +1 passes the recovery threshold on half the ±1 cases. Its expected squared error is 2. Predicting zero passes on none, with squared error 1. The paired rare-effect score must include a zero-change comparator. Thresholded recovery alone can prefer a worse prediction.

## Accounting for the gap

Keep every accepted hybrid prediction unchanged. On each rejected panel, replace the default CNN with one already available model. The choice is fixed across panels for each row in this table. No test-time oracle chooses the better option on individual panels. Five of the ten large-budget signal panels and all ten label-shuffled panels have permutation p above .05, exactly matching the sets with no admitted change.

| Fallback on rejection | Clean MSE | Label-shuffle MSE | Rare recovery | Decoy specificity |
|---|---:|---:|---:|---:|
| Original CNN | 237.71 | 299.97 | 8.80% | 31.5% |
| Constant | 198.88 | 217.80 | 2.04% | 79.0% |
| Admitted prior | 170.96 | 217.86 | 4.80% | 56.3% |
| Prior stack | 170.96 | 218.11 | 4.80% | 56.3% |
| Hybrid without permutation veto | 171.09 | 218.12 | 4.84% | 54.9% |

Replacing only the rejected predictions by the admitted prior reduced the observed gap to using that prior everywhere from **66.826 to 0.073 MSE** (paired interval for the remaining gap −0.172 to +0.298). Nearly all the deficit was attributable to what happened on rejection. The small residual interval supports neither a hybrid advantage nor formal equivalence. Switching between fitted methods can change calibration and invalidate the separate bounds. No safety or familywise guarantee is claimed for the replay.

The CNN's rare-recovery difference between signal and a whole-row label shuffle was −0.29 percentage points (paired interval −2.19 to +1.80). For the admitted prior the difference was +5.00 points (+3.80 to +6.25), but rare squared effect error increased by 1.58 (0.86 to 2.45). This combination is consistent with some recovered effects and some very large errors. It cannot establish which mechanisms were learned. All intervals here are exploratory, unadjusted percentile bootstraps across ten panels.

[Individual fallback decisions](results/fallback.tsv) · [Aggregates](results/fallback.summary.tsv) · [Signal minus label shuffle](results/fallback.control.tsv). A follow-up should preselect the fallback independently, shrink the incumbent before testing additional predictive contributions, and test the entire policy under broken association.
