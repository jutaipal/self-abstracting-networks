# Reversible analytical repairs

27 December 2026 · CPU pilot following [the analytical plumber experiment](PLUMBER.md)

**Keep an unedited version available.** A brief trial with independent confirmation prevented much of the early damage from editing weak features. After longer training the trial alone left some damage. Choosing once between two complete trajectories came close to leaving the network alone. No reliable weak-feature advantage over leaving it alone emerged.

## Results

Mean RMSE on unseen pairs belonging to the planted weak interaction. Lower is better. All arms had identical training data, initialisation and temporary prior guidance. The unedited arm kept training throughout.

| Decision | Injection 316 | Injection 1000 | Plumber 316 | Plumber 1000 |
|---|---:|---:|---:|---:|
| No edits after prior release | .381 | .422 | .381 | .422 |
| Accept all training-loss improvements | .422 | .478 | .408 | .467 |
| Roll back using fresh confirmation | .378 | .450 | .377 | .445 |
| Roll back with extra weight on the prior | .396 | .460 | .385 | .462 |
| Choose between entire trajectories | .378 | .420 | .377 | .427 |

- At 316, plain rollback reduced weak RMSE versus automatic acceptance by .045 for injection (paired change −.064 to −.026) and .031 for the plumber (−.053 to −.011). Overall test RMSE fell from .315 to .294 and from .307 to .292 respectively. The corresponding unedited overall RMSE was .288. Signed weak recovery with the plumber rose from .620 to .647, close to .650 unedited.
- At 1000 the plumber's plain rollback still had .022 more weak error than no edits (interval +.006 to +.040). Choosing between full trajectories reduced this gap to .004 (−.005 to +.017). Full-trajectory selection tied no edits in 25/32 plumber worlds and 26/32 injection worlds. Its success largely reflected preserving the baseline. The extra prior weighting did not improve the weak means.
- Among 64 actual early plumber proposals on the plain rollback trajectory, 35 raised weak test RMSE after 24 steps. Confirmation caught 29, missed 6 and rejected 16 of the 29 other proposals. These are retrospective diagnostic counts, not independent experimental replicates. Confirmation measures noisy prediction damage across all pairs and can disagree with the rare subset.
- For strong interactions the plumber with full-trajectory selection improved rare RMSE from .493 unedited to .466 at 316 (paired change −.054 to −.003), and both reached .478 at 1000. In the null, overall 316 RMSE was .328 unedited, .340 always edited and .329 with plain plumber rollback. With shuffled templates the weak RMSE remained high (.544 unedited, .535 plain rollback). Label permutation gave overall errors above 2.9 at 316.

## Design

The [runner](rollback.py) uses 32 fresh independent seeds 82101–82132. The same seed pairs five conditions and all methods. Each 32 by 32 table has 512 training, 192 confirmation and 320 test pairs. Identities recur across splits, so this measures unseen combinations of familiar entities. The related source template is deliberately informative. The previous study's rank-three model starts with a dormant path. Training residuals select a noisy template at 178. Temporary attraction ends at 214. No subsequent control sees the true rare mask or clean effects during fitting.

- At steps 230, 280, 400, 500, 680 and 840 the two [repair rules](plumber.py) propose edits. The always policy keeps every proposal that lowers regularised training loss. A rejected training proposal is a no-op for all policies.
- For each monitored path, copy all four parameter arrays before the edit. Full-batch GD has no momentum state. Advance the saved and edited versions through the same 24 updates. If the edited version fails to lower confirmation squared error, restore the equally trained unedited version, including both offset arrays. This is equivalent to restoring the checkpoint and replaying those unedited steps. Each visit consumes a new, disjoint block of 32 confirmation cells, even if there is no change. The weighted variant multiplies each cell loss by 1 + 1024 times the squared, unit-normalised template entry. This increases attention to prior-supported pairs but leaves very few influential observations per decision.
- The separate whole-trajectory comparator keeps both the original unedited path and the always-edited path. It chooses the smaller error on all 192 confirmation cells at each reported endpoint, breaking ties in favour of the original. Its choices never affect training. Evaluations at 316, 562 and 1000 are repeated measures. No test scores choose a checkpoint. Full selection needs two trajectories. The short trial retains one extra model for six windows of 24 updates, 144 extra GD updates per 1000 before accounting for diagnostics. This compares equal training ages, not equal computational cost.
- All rollback decisions use only noisy confirmation labels, with the same original observations available to each policy. Test outcomes are scored after sequential fitting. The primary comparison is plain rollback against always editing and no editing on weak pairs at 316, with 1000 for persistence. Intervals are descriptive, unadjusted 95% paired percentile intervals with 10,000 world resamples. No predictions for new motif families or PWM500 are established.

## Reproduction

Run from this folder with Python 3.12 and NumPy 2.3.5. Commands regenerate the tracked outputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python rollback.py && python check_rollback.py > memory/check.log && python rollback_summary.py' > memory.log 2>&1 &
```

- [Raw tables](memory/) include checkpoint scores and per-edit logs. The logs contain training gain, noisy confirmation MSE changes, the restore decision and post hoc test RMSE changes (edited minus unedited). They omit no-op proposals. [Decision counts](memory/decisions.tsv) classify a positive test RMSE change as harmful.
- [Means](memory/means.tsv) and [paired comparisons](memory/pairs.tsv) come from [the summary script](rollback_summary.py). Signed recovery uses half the planted effect in the correct direction above true bulk. Off-block false positives use the same absolute threshold. Null uses the weak threshold .25 and its original block location for diagnostics. Cat and excess measure the rate and mean positive excess of absolute error above 1.6. Kept counts cumulative accepted post-prior changes.
- [Tests](check_rollback.py) forced every rollback and every acceptance, reproduced both reference paths, matched the previous implementation's RMSE and edit counts on one seed for weak, strong and null conditions, and replayed one seed per condition with hidden test labels replaced by NaNs. [Checks passed](memory/check.log).
