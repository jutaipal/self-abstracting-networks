# R018 Linux sample-size sweep — 21 December 2026

Returned archive SHA-256: 3f2e0fcf61cc4cfdf3532f7158963c34e47a15070dd19dac6460d0dcf500e7e5. The original 227 MiB archive is retained in the user's files. This commit preserves all per-fit rows (gzip partitions by size and scenario), summary, paired estimates, cost, sign-flip counts and parameters. The 1,920 NPZ checkpoints remain in the original archive; they are not duplicated in Git.

## Completeness

128 fresh seeds (18200–18327), three sizes (256, 512, 1024), five scenarios and 11 methods. All 21,120 unique fit rows and 1,920 checkpoint names are present. Recomputed group means of weak/total recovery, false counts, family error, risk and timing agree with the supplied summary. Archive parameters record source digests and Linux package versions. No rerun of the whole experiment or per-checkpoint array verification performed.

## Competing mechanisms

Weak confirmations (out of four) / independent excess MSE.

| Method | n=256 | n=512 | n=1024 |
|---|---:|---:|---:|
| Group lasso | .047 / .0588 | .320 / .0355 | 1.453 / .0203 |
| Rank-two regression | .109 / .0972 | .898 / .0347 | 1.852 / .0154 |
| One revised axis | .016 / .0686 | .250 / .0404 | 1.133 / .0196 |
| Two axes, one pass | .016 / .0655 | .789 / .0254 | 1.711 / .0108 |
| Two axes, revised | .031 / .0629 | .820 / .0248 | 1.711 / .0109 |

At 512 rows, paired gain for recursive2 vs recursive was .570 weak (SE .075) and −.015609 excess MSE (SE .000430). Against rank-two regression, −.078 weak (SE .047) and −.009924 MSE (SE .000482). At 1024 rows the latter differences were −.141 weak (SE .038) and −.004518 MSE (SE .000185). Against once2 the weak gain was .031 (SE .027) at 512 and zero (SE .019) at 1024. Revision modestly reduced risk at 512 (−.000589, SE .000104), but not at 1024 (+.000064, SE .000084). The second direction is valuable; iteration does not convincingly increase sensitivity beyond the matched one-pass model. At 256 rows group lasso had better mean risk than recursive2. Rank-two regression had the best weak recovery among these controls at every size.

## Generalisation and nulls

Shared profiles at 1024: merge-only recovered 3.117 weak but excess MSE .0359; recursive1 recovered 1.797 weak with .0108 MSE. Unrelated profiles at 512 favour group lasso (.0324 MSE vs .0410 recursive2); at 1024 row shrinkage also beats recursive2 (.0182 vs .0210). These are adverse controls, not a universal improvement.

Pure-null recursive2 realised false family rates 6.25%, 4.69%, 7.81% over 128 seeds per size; integrated sign-flip estimates 4.56%, 4.54%, 4.35%. Whole-response permutation rates 7.81%, 11.72%, 7.81%, respectively, indicate miscalibration under the permuted non-unit-noise stress test. Independent confirmation requires an appropriate variance or permutation calibration for application to real data. Group lasso often selects fewer nonzero candidates, making family-error comparisons conservative for it. Do not infer discoveries from predictive risk alone.

## Computation to solution

Competing scenario, exploratory joint target in R018 protocol. Across the three attempted sizes, success counts out of 128 and mean cumulative standalone fit milliseconds including unsuccessful runs:

| Method | Success | Mean ms |
|---|---:|---:|
| Rank-two regression | 101 | 5.19 |
| Two axes, one pass | 95 | 8.70 |
| Two axes, revised | 97 | 15.39 |
| One revised axis | 40 | 14.12 |
| Group lasso | 65 | 478.43 |

Timing excludes data generation, evaluation, confirmation and I/O. Rank-two regression wins this joint target even though two-axis shrinkage improves mean prediction. No substantial compute advantage from recurrence over matched one-pass fitting.

## Conclusion

Prioritise mechanisms whose conditional evidence can be discovered independently of the predictive weighting. Compare future recursive models against rank-two and higher-rank regularised regression and one-pass controls. Preserve the negative results for iteration. R019 whitening and filtering were not part of this sweep.
