# When do weak effects become predictable?

[Protocol](../FOG_PROTOCOL.md) · [Earlier pilots](../FOG.md) · [Linux archive](fog_results.zip) · [Analysis](analyse.py) · [Figure](fog.svg)

The 60-seed Linux experiment supports partial recovery in a supplied dictionary of synthetic features. Evidence-based shrinkage helped most when observations were sparse. In the primary condition, jointly fitting the bank with learned inhibition gave better predictions than staged fitting.

## Prediction and recovery

The table compares ordinary joint fitting with staged fitting plus inhibition and shrinkage. Each entry shows the two means across 60 paired seeds. R² uses noisy held-out responses and the training mean. Clean MSE uses the known noiseless signal. Overall skill scores independent interventions on six weak features and 42 decoys. A prediction of zero change scores zero, and perfect recovery scores one.

| Condition | R² | Clean MSE | Overall skill |
|---|---:|---:|---:|
| Primary, 48:1 | 0.999863 → 0.999862 | 0.00457 → 0.00482 | 0.931 → 0.936 |
| Rare, 48:1 | 0.999329 → 0.999389 | 0.00782 → 0.00351 | 0.669 → 0.817 |
| Rare, high overlap, 4:1 | 0.89475 → 0.93694 | 0.03939 → 0.00737 | −3.518 → 0.465 |
| Rare, high overlap, 120:1 | 0.97636 → 0.99978 | 10.645 → 0.05675 | −1340.537 → −2.577 |

The first two rows use 1,024 fitting examples and correlation 0.90. The last two use 256 and 0.97. The threshold changes from 1 to 1.65 for **all** features in rare conditions. High ratios inflate the contribution of dominant features to R². Compare models within each row.

* **Primary test.** The staged model increased clean MSE by 0.000251 (paired 95% interval 0.000024 to 0.000488). Adding inhibition to joint fitting instead reduced clean MSE to 0.00291 and raised overall skill to 0.946. It improved both metrics on all 60 seeds.
* **Rare responses.** Staged fitting with shrinkage and inhibition improved both metrics on all 60 seeds against ordinary joint fitting. Clean MSE fell 55%. The R² gain was 0.000060 (0.000054 to 0.000067). At 4:1 with high overlap the R² gain was 0.0422 (0.0378 to 0.0467).
* **Masking.** Raising the strength ratio from 4 to 120 caused less deterioration in overall skill with the staged model than with ordinary joint fitting in 14 of 18 matched settings. The primary sample size, overlap and threshold were an exception. Overall skill fell by 0.037 versus 0.025 there.

## Does the learner find anything beyond the supplied anchors?

A model restricted to supplied features achieves positive mean overall skill in 70 of 72 conditions despite being unable to recover a single hidden feature. This motivated an **exploratory** score restricted to the 45 unlabelled candidates. It gives zero to a learner predicting no change on any of them.

For each seed let H be the mean intervention error on the three hidden features, P their mean true squared response and D the mean squared response to 42 decoys. The new score is

**Net skill = 1 − (3H + 42D)/(3P) = hidden skill − 14D/P.**

Average these scores across seeds. Omit the all-null control where P is zero. This measures aggregate predictive utility across candidates. A positive value does not identify every correct feature.

![Positive mean net skill in 49, 52 and 64 conditions. With 1,024 fitting rows under extreme masking, 0, 15 and 45 seeds respectively show positive net skill.](fog.svg)

**a** Counts across the 72 grid conditions. **b** The hardest overlap, rarity and ratio held constant. Lines connect the same simulation seeds across nested fitting sizes. The three series start at zero. The staged arms use the same inhibition and differ in shrinkage.

| Fitting rows at 120:1, ρ = 0.97, threshold 1.65 | Joint net skill | Staged with inhibition and shrinkage, net skill (95% interval) | Positive seeds, joint → staged |
|---:|---:|---:|---:|
| 256 | −2852.75 | −5.651 (−7.641 to −3.921) | 0 → 0 |
| 1,024 | −3.073 | 0.069 (−0.085 to 0.212) | 0 → 45 |
| 4,096 | 0.430 | 0.718 (0.661 to 0.770) | 51 → 59 |

At 256 rows, staged hidden skill averaged 0.586 but the decoy cost was 6.237. At 1,024 the majority of seeds succeeded, with uncertainty about the sign of the mean. By 4,096 the mean was clearly positive for both methods. The experiment does not establish a fourfold sample saving.

At the less extreme rare 48:1 condition, net skill rose from 0.377 to 0.681. Reduced decoy cost accounted for 0.296 of the 0.304 increase (97%). Hidden skill rose by only 0.0078. This decomposition concerns the intervention score, not the change in R².

## What made the difference?

[Comparisons](comparisons.tsv) count conditions where paired seed means improved. The grid reuses seeds and the counts are descriptive.

| Change | Lower clean MSE and higher overall skill | Higher R² and higher overall skill |
|---|---:|---:|
| Joint fitting, add inhibition | 66/72 | 66/72 |
| Ordinary joint to staged with inhibition and shrinkage | 51/72 | 50/72 |
| Staged with inhibition, add shrinkage | 71/72 | 71/72 |
| Staged with shrinkage, add inhibition | 61/72 | 59/72 |
| Delay candidate entry alone, matched adjustable angles | 22/72 | 22/72 |

With shrinkage, 64 conditions had positive mean net skill with or without learned inhibition. The number with a positive lower pointwise interval bound was 61 with inhibition and 60 without it. Joint fitting reached 49 and joint fitting with inhibition reached 51. Staged fitting improved hidden-only skill over ordinary joint fitting in just 30 conditions when both shrinkage and inhibition were active.

**Exploratory crossover.** The gated staged model with shrinkage beat the gated joint model on both clean MSE and overall skill in 36/36 conditions with roughly 13–51 expected above-threshold observations per feature (256 rows at either threshold, or 1,024 at 1.65). In the remaining 36 conditions with 162–650 expected observations, staged fitting won 4, joint fitting won 23 and the metrics disagreed in 9. These counts use the standard normal upper tail and describe soft activations approximately. We did not test the intervening range.

**Next experiment.** Keep the same learnable angles and test the residual-evidence penalty in a jointly trained bank. Cross it with staged versus simultaneous entry and learned versus scalar inhibition. Freeze the design before testing fresh seeds at intermediate support. This would separate the benefit of shrinking unsupported candidates from the benefit of fitting anchors first. Include a candidate bank missing some true directions.

## Checks and reproducibility

The original [runner](../linux_fog.sh) used seeds 3001–3060, eight updates, 12 models, 72 grid conditions and four controls. Each fit uses 256, 1,024 or 4,096 fitting rows, 512 validation rows for ridge selection and 1,024 independent test rows. The 54 inputs include six supplied dominant features, three supplied weak features and 45 candidates. The staged fit revises nine supplied directions before fitting the full readout. Shrinkage uses training residuals to increase ridge penalties smoothly on poorly supported candidates. Joint fitting can revise all 54 angles.

Training and validation outcome rows were permuted independently as intact three-output vectors in the permutation control. Staged inhibition with shrinkage gave mean R² −0.0164 and net skill −2.85, with 3/60 positive net scores. With all weak effects absent the mean per-decoy squared response was 0.0000764. These controls are at the primary settings only. Independent draws share the same generating families and dictionary. No biological sequences, unseen families or measured expression outcomes were tested.

From this directory, with NumPy, pandas and Matplotlib installed, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd .. && python -m unittest -v test_fog)
python analyse.py fog_results.zip --replay
python plot.py
```

The audit checks archive integrity, source hashes, panel completeness, all 54,720 records, reported means, paired contrasts and masking tables. Replay compares seed 3001 in primary and hard120 across all 12 methods, excluding timing. All five tests passed, including test-data isolation and same-seed repeatability. The Linux archive records Python 3.10.4 and NumPy 1.24.2. Analysis used NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8.

[Intervals](intervals.tsv) report means or method minus comparator when the minus column is populated. Positive counts refer to the signed metric or difference, including errors for which smaller is better. [Net skill](net.tsv) covers the full grid. [Coverage](coverage.tsv) counts positive means and favourable ratio contrasts. Intervals are pointwise percentile bootstrap estimates using 10,000 paired resamples of 60 seed IDs (seed 9061), with the same resamples across settings. No correction for searching across conditions was applied.
