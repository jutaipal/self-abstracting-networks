# Linux transfer and Mac task sharing | 19 December 2026

These are two different synthetic prediction experiments. The Linux run tested whether groups learned on one task help predict another. The Mac run tested whether compressing differences among five tasks improves the same trained network. The results do not compare hardware.

## Linux · CPT001

The conservative selector beat the source-pretrained MLP and the CNN on mixed-task prediction in **100 of 100 seeds** after averaging over the four size and noise settings within each seed. It recovered shared structure well but struggled with the two target-specific pair effects.

| Mixed condition | Test excess MSE ↓ | Strictly unseen pair recovery ↑ | MSE on private pairs ↓ |
|---|---:|---:|---:|
| Guarded private refinement | 0.792 | 96.9% | 23.18 |
| Conservative selector | 0.826 | 96.3% | 23.15 |
| Source-pretrained MLP | 5.289 | 59.3% | 21.63 |
| CNN | 9.112 | 30.5% | 22.14 |

Test excess MSE measures squared prediction error against the noiseless response on independent examples. The conservative selector reduced it by 4.463 relative to the source-pretrained MLP (paired 95% interval for the reduction 4.317 to 4.610). Its private-pair MSE **increased** by 1.523 (0.498 to 2.548). Aggregate accuracy can hide a loss of specific effects.

A strictly unseen active pair never occurred together in target training or validation. Recovery requires a predicted effect between 0.5 and 1.5 times the true signed effect. Percentages average the recovery fractions per run. Many unseen pairs follow a common rule in this generator, so these figures do not establish recovery of arbitrary unseen interactions.

The advantage of model selection showed up when transfer was inappropriate. In the unrelated condition the conservative selector chose a target-only model in 398 of 400 settings. Its excess MSE was 0.768, close to target-only linear regression at 0.767 and below guarded private refinement at 2.604. In mixed tasks guarded private refinement alone did slightly better than selection.

**Coverage.** All 24,800 model records were complete. The 1,200 matched blocks cross 100 seeds (68301–68400), three conditions, two target sample sizes (350, 900) and two noise levels (1.5, 2.5). The structure oracle exists only for shared and mixed conditions. All 6,000 neural fits recorded 350 target epochs. Validation selected the checkpoint, including epoch zero where applicable. The source-pretrained MLP uses the source observations. The plain CNN does not. Compute and parameter budgets differ.

## Mac · PT005 snapshot

The comparison uses equal mixing of the two outputs. Adaptive selection chooses rank 0, 1, 2 or 4 on calibration data. The reference keeps all four directions of task variation in the same fitted network. Both metrics are higher-is-better. AP is average precision. Correlation uses dense ranks on positive examples only.

| Condition | Training rows per task | Δ AP | Δ correlation | Both improved | Both fell | Unchanged |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 2,048 | +0.01060 | +0.01501 | 758 | 0 | 0 |
| Mixed | 2,048 | +0.00053 | +0.00090 | 199 | 80 | 342 |
| Mixed | 8,192 | −0.00017 | −0.00025 | 2 | 45 | 696 |
| Mixed | 16,384 | −0.00015 | −0.00015 | 1 | 29 | 723 |
| Conflict | 2,048 | +0.00083 | −0.00285 | 0 | 0 | 720 |
| Unrelated heads | 2,048 | 0 | 0 | 0 | 0 | 758 |

The remaining seeds had a tradeoff or only one metric changed. In the primary mixed 2,048-row comparison, pointwise paired 95% intervals were +0.00037 to +0.00069 for AP and +0.00064 to +0.00115 for correlation. Excluding the launch-check seed 96001 gave +0.00053 and +0.00089. For the lowest AP among tasks the interval included zero. For unrelated heads, all sizes retained rank 4 throughout. In conflict at 2,048 rows all 38 changed predictions gained AP and lost correlation. The snapshot tests discrete rank selection. Continuous weighting and the two-fold check are [separate experiments](../../benchmarks/pt005_task_sharing/PARTIAL_SHARING.md).

**Coverage.** The snapshot contained 9,103 finished trials (218,472 rows). We kept the 758 complete 12-trial cycles (96001–96758) and excluded all seven trials of the unfinished cycle 96759. The runner's live overview uses every finished trial, so its seed counts can differ by one.

## Tables and interpretation

- [Paired comparisons](paired.tsv) give method minus reference, pointwise 95% Student t intervals on paired seed differences, and counts of strictly lower and higher values. Ties count towards neither. These are exploratory comparisons without multiplicity correction. The same seeds recur across settings.
- [Linux method means](linux_means.tsv), [size and noise breakdown](linux_cells.tsv) and [conservative choices](choices.tsv) cover all conditions. Linux comparisons first average available settings within each seed. Undefined metrics are omitted, never replaced by zero.
- [Mac method means](mac_means.tsv) and [rank and outcome counts](mac_counts.tsv) use complete cycles and the equal rule. Each metric averages five tasks before the seed comparison. The worst-task metrics use each method's own minimum.
- Operation counts are estimates from the original runners. The cost to the best checkpoint differs from full training cost. Compressed variants reuse a network. Do not add their training costs or compare these columns as hardware measurements.

## Reproduce from the two original archives

The public record includes aggregate values and the [analysis script](audit.py). Input archives, individual prediction records and training histories stay outside this directory. From a fresh output directory with Python, NumPy, pandas and SciPy, run

```sh
python3 /path/to/audit.py /path/to/linux-results.zip /path/to/mac-9010-snapshot.zip
```

The script writes the six TSVs in the working directory. It checks archive integrity, manifests and coverage and reads tables without executing bundled code. Versions used were NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. The manifest code hashes match [CPT001](../../benchmarks/primitive_transfer/) and [PT005](../../benchmarks/pt005_task_sharing/) at commit `d462e99ce82d7374bffd68295de90adc92f9875d`.

| Input | SHA-256 |
|---|---|
| Linux ZIP | `d8f7587532a3a12f2d5d0e7599d7538e7abefc7c557318fb54601433d7e562b4` |
| Mac snapshot ZIP | `c2f93dd2a3b4da8d799616a7a60c3f95e948326c91f8374ee700b31975f93470` |
