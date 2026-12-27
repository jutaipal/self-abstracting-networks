# Do analytical repairs help a wider model?

Follow-up to [rollback](ROLLBACK.md). The most useful edit depended on whether the prior was informative. Protect a good weak prediction and allow refitting when the prior is misleading. How to recognise those cases before seeing the test outcome remains open.

## Controlled increase in width

I expected that spare paths might preserve exceptions during a repair. On the original 32 × 32 task, increasing the number of paths from 3 to 7 (256 to 512 parameters including offsets) instead made weak predictions worse. The widths share the same first three initial paths, examples, noise, templates and training schedule on 24 fresh paired worlds (83101–83124).

At step 316, with a prior and no subsequent edits, training RMSE fell from 0.232 to 0.157. Rare test RMSE rose from 0.371 to 0.499, worse on 22/24 worlds (mean change +0.127, paired bootstrap interval +0.079 to +0.179). Overall test RMSE rose from 0.321 to 0.458. The wider model already selected the related template less often before repairs (17/24 vs 22/24). At 1000 steps rare error was still higher (0.556 vs 0.459). Extra paths may absorb the residual used for discovery. This comparison leaves regularisation and step size fixed.

## More data and more underlying factors

A separate follow-up used 16 fresh paired worlds (84101–84116), 64 × 64 entries, seven paths and 1,024 parameters. The table gives mean test RMSE against noiseless truth. Lower is better. Each cell shows step 316 → 1000 except the last column, which uses step 1000 only.

| Training and selection | Weak, rare | Strong, rare | Weak, all | Weak, rare with shuffled prior |
|---|---:|---:|---:|---:|
| Gradient descent without prior | .621 → .547 | .752 → .386 | .365 → .334 | .547 |
| Prior, no repairs | .418 → .373 | .567 → .384 | .375 → .302 | .561 |
| Refit, always | .436 → .396 | .523 → .384 | .340 → .309 | .421 |
| Refit, per edit | .413 → .391 | .523 → .384 | .336 → .306 | .434 |
| Refit, weighted per edit | .426 → .386 | .528 → .384 | .340 → .305 | .428 |
| Refit, whole trajectory | .396 → .370 | .524 → .384 | .333 → .301 | .437 |
| Plumber, always | .411 → .382 | .515 → .384 | .350 → .305 | .503 |
| Plumber, per edit | .405 → .374 | .516 → .384 | .348 → .303 | .508 |
| Plumber, weighted per edit | .405 → .375 | .520 → .384 | .348 → .303 | .512 |
| Plumber, whole trajectory | .405 → .371 | .515 → .383 | .347 → .301 | .537 |

- **Good prior.** On weak interactions the prior without repairs beat gradient descent in 16/16 worlds at step 1000 (−0.174, interval −0.221 to −0.124). Signed recovery rose from 36.2% to 67.8%, off-block specificity from 61.1% to 63.7%. Large errors above 1.6 fell from 0.073% to 0.029% and mean excess from 0.000106 to 0.000047. The template was identified in all 16 worlds. The shuffled control with the same schedule supports a real contribution from prior information.
- **Memory.** Always refitting hurt weak predictions with a good prior (+0.023 vs no repairs). Whole-trajectory selection beat always refitting in 14/16 worlds (−0.026, interval −0.042 to −0.012), yet tied no repairs in 15/16. Weighting the short rollback checks helped a little vs always refitting. Neither short rule reliably improved on leaving the prior alone.
- **Misleading prior.** With the same weak targets and shuffled template coordinates, always refitting beat no repairs in 15/16 worlds (−0.140, interval −0.187 to −0.095). Whole-trajectory selection gave up some of that benefit. The direction of the refit effect reverses with prior quality. Selecting a strategy from test performance would overstate what is deployable.
- **Strong signal.** Plumber cut rare RMSE at step 316 in 13/16 worlds (−0.052 vs prior alone, interval −0.073 to −0.031). Always and whole gave the same early result. By step 1000 even ordinary gradient descent had nearly caught up. No wall-clock speedup established.
- **Controls.** Removing the interaction while preserving the bulk gave overall RMSE .303 with the prior, .304 with whole refit and .302 with whole plumber at 1000. Shuffling labels separately within training and confirmation destroyed performance (all overall RMSE >3.1). That stress test destroys row and column structure. The matched null and shuffled-prior controls retain the structured background.

## Design and limits

The two tasks respectively use 512/192/320 and 2048/768/1280 disjoint training/confirmation/test pairs. Rows and columns recur across splits, so this measures interpolation on new pairs of familiar identities. Two or six dense orthogonal factors with equal total squared amplitude sit under row and column offsets, a signed 7 × 7 or 14 × 14 block (magnitude 0.5 or 1.6) and independent Gaussian observation noise (SD 0.3). One of 16 noisy source templates intentionally shares 6/7 or 12/14 support positions per axis, with no shared target observations. Larger templates may be easier to estimate. Only the first study isolates width. The second changes task complexity and information together. Neither estimates a scaling law or establishes autonomous discovery.

Ordinary gradient descent starts with all paths active. The other arms reserve the third path until step 178, use training residuals to select a template, then pull toward it for 36 steps. Refit alternates gradient descent with analytical replacement along the weakest direction. Plumber uses curvature and a line search. Both require improved penalised training fit. For short rollback, train a saved unedited copy for the same 24 steps and restore it if the edit fails on a fresh confirmation fold (six visits, 32 or 128 pairs each). Weighted checks emphasise template support. Whole selection carries two complete trajectories, choosing at each reporting step on all confirmation data, without feeding the choice back into training. It costs an extra trajectory. Short rollback needs another state during trials. Peak memory and per-arm runtime were not profiled.

[Means](width/means.tsv) include step 562, signed recovery, false positive rate, catastrophic error rate and mean excess. [Contrasts](width/pairs.tsv) use 10,000 paired seed bootstrap draws (85103), descriptive 95% intervals without multiplicity correction. Steps share a trajectory. [Raw scores and edit audits](width/) include the null, shuffled prior and permutation failures. Test changes in audits are calculated offline. [Checks](width/check.log) cover forced acceptance and restoration, masked test-label replay of the first seed for each condition, split and initialisation checks, and earlier regressions.

The smallest follow-up is to vary source overlap within a fixed rank and sample size, then test a confirmation-only choice between leaving the prior alone and refitting. A gain must hold against both fixed policies on fresh worlds. PWM500 and transfer to new identities remain untested in this inexpensive synthetic pilot.

## Reproduce

From this directory with Python 3.12.16 and NumPy 2.3.5, four CPU workers for the simulations. The commands regenerate the width tables.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python width_pilot.py && python width_large.py && python width_summary.py && python check_width.py && python check_rollback.py && python check_plumber.py' > width-run.log 2>&1 &
```
