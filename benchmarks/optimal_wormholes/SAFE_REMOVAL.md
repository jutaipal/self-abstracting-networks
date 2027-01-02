# When can we remove a fitted primitive under distribution shift?

**A training sample gives an exact answer for a specified set of changes in the distribution. It cannot tell us how far the future distribution will move.** The useful output is the largest shift a proposed removal can withstand, together with the error and work limits that define it.

The four new series did not establish an advantage over ordinary MDL. With a twofold weight limit, all six accepted deletions met the error tolerance. Two increased traffic prediction error. Requiring a separate comparison against the unchanged model cut this to two deletions, both of which improved future RMSE. Ordinary MDL met the error tolerance more often because it abstained less.

[Protocol frozen before fitting](SHIFT_PROTOCOL.md) · [Lean proof](SafeRemoval.lean) · [Executable selector](ShiftMain.lean) · [Locked choices](shift_results/locked.tsv) · [Results](shift_results/summary.tsv) · [Individual cases](shift_results/cases.tsv)

## The training-only test

Fit the Semantic Composer on an initial period. Keep coefficients and thresholds fixed. On a later tail of the training data, split observations chronologically into eight equal blocks. For a proposed deletion, measure squared loss Lᵢ on each block, expressed here as a mean. Sort losses from highest to lowest. A future mixture may put rational mass at most 1/k on each block, summing to one. Its maximum weight relative to equal weighting is 8/k. For k = 8 the mixture is fixed. For k = 4 any one block can double its mass. For k = 1 any observed block may dominate.

**Exact condition.** Let B be work available, C the work already paid including the decision, R the cost of executing the reduced program, e an RMSE limit, and r an extra allowance for mean squared loss outside the mixture model. Removal is feasible under every allowed weighting precisely when

$$
C+R\le B,\qquad \frac{1}{k}\sum_{i=1}^k L_{(i)}+r\le e^2.
$$

For a threshold t separating the k largest losses from the rest, any legal mixture has loss at most t plus the sum of the positive excesses over t divided by k. Equal weights on the k worst blocks attain the bound, including ties. [Lean 4.16](shift_results/axioms.txt) checks the upper bound, witness, equivalence and residual slack using integer losses and rational weights represented by a common denominator. The implementation multiplies through by block size and uses squared residuals after rounding both values to 0.001 fitting standard deviations. [The driver](ShiftMain.lean) checks the split used by the proof. Data loading, numerical fitting and equivalence of physical units to the chosen charges are outside the proof.

Search k from 1 to 8. The first passing k gives the most extreme supported weighting on this grid. A zero in `min_k` means none qualifies or the policy declined to emit a program. For any passing k, the unused MSE margin is e² minus the average of the k largest losses. A shift beyond reweighting is covered only if its excess over this envelope fits that margin. We used r = 0. Neither a bound on a new environment nor the true future weight cap is inferred from past observations.

**Preserving performance is a second condition.** To guarantee no increase relative to the fitted parent within the same shift set, compute each block's reduced loss minus parent loss on the same examples. Require the average of the k largest differences to be at most zero. Sort these differences separately from absolute losses. One common offset makes them nonnegative in the integer implementation. We test the actual joint deletion. Adding the individual effects of deleting two terms can miss a cross term. This extends the [earlier conditional term study](https://github.com/jutaipal/self-abstracting-networks/blob/366de2fb2155b3231f84270742cf3ade3ac4aedb/benchmarks/urhasa/intrinsic/stability/TERMS.md) to whole-program error.

**Unrestricted shift is unidentifiable.** The theorem `unseen_failure` gives two futures with the same observed training sample and opposite uniquely safe choices. Choosing a shift class is an assumption. Neither a seed sweep nor a small empirical residual eliminates this limitation.

## What was measured

The task predicts the mean during the final eight hours of each day from the first sixteen hours, reduced to eight two-hour means. The following four UCI datasets were fresh to this study. Each is CC BY 4.0. We aggregated readings to complete hourly and daily blocks and standardised by the fit period only. No calendar, later inputs or weather covariates entered the prediction.

| Source and attribution | Fit days | Calibration days | Future days | Future period |
|---|---:|---:|---:|---|
| [Seoul rentals, S. Easwaramoorthy](https://doi.org/10.24432/C5F62R) | 182 | 80 | 85 | Sep–Nov 2018 |
| [Metro Interstate traffic, J. Hogue](https://doi.org/10.24432/C5X60B) | 396 | 296 | 517 | Apr 2017–Sep 2018 |
| [Appliance energy, L. Candanedo](https://doi.org/10.24432/C5VC8G) | 68 | 24 | 27 | Apr–May 2016 |
| [Tetouan power, A. Salam and A. El Hibaoui](https://doi.org/10.24432/C5B034) | 182 | 80 | 84 | Oct–Dec 2017 |

Calendar halves and quarters define the periods, with seven-day gaps. Incomplete days are excluded. Traffic timestamps with repeated weather records were collapsed only after checking count agreement. The home and power data were averaged from six readings per hour. The latter uses Zone 1 only. Adjacent days can be dependent. The last period is untouched until decisions have been recorded. Replacing future inputs left earlier features unchanged. [Split manifest](shift_results/splits.tsv) · [Readers and hashes](shift_data.py)

A single full six-family SC fit uses the [prior interpreter](DISCOVERY.md). First try whole-family withdrawals and then single and paired term withdrawals, excluding duplicate programs. All lossy alternatives must be strictly smaller. Retain the lowest conditional executable plus Rice residual code among feasible alternatives and the parent, breaking ties by work then stable order. If no form qualifies, abstain. The unconditional parent is a diagnostic baseline. Minimum code length need not minimise prediction error.

The previous 88-unit full probe includes its family sweep. Add one dispatch and two units per candidate for encoding and checking, reserving parent execution when admitting a prefix. One execution batch costs one plus the number of recipe nodes and readout terms. These are hard abstract charges, separate from wall time. Common ingestion and offline auditing are outside the budget. For the primary archive the median cold parent cost was 94 ms of process CPU and building and checking the candidate records took about 1.2 ms, excluding the separate Lean audit and future evaluation. [Timing](shift_results/cpu.tsv)

## Frozen outcomes

Primary B = 256 and e = 1 fitting SD. The table pools the primary seed 17011 with two repeats, 18013 and 19001. These twelve jobs reuse four datasets. They are not twelve independent experiments. Passed counts require emitting a model and meeting the future RMSE cap. Savings compare compiled payloads with unchanged parents on emitted jobs. Abstentions earn no savings.

| Policy | Emitted | Lossy removals | Passed | Worse RMSE than parent | Payload bits saved | Execution units saved |
|---|---:|---:|---:|---:|---:|---:|
| Unconditional parent | 12 | 0 | 12 | 0 | 0 | 0 |
| Ordinary mean + MDL | 12 | 8 | 12 | 2 | 937 | 37 |
| Twofold weight cap | 7 | 6 | 7 | 2 | 730 | 27 |
| Twofold plus paired check | 7 | 2 | 7 | 0 | 344 | 11 |
| Worst observed block | 6 | 5 | 6 | 2 | 655 | 26 |

On the **primary seed alone**, the twofold rule reduced one model, retained one and abstained twice. The paired check removed nothing. Ordinary MDL made two removals and all four ordinary decisions met the cap. The household parent was intercept-only and offered no further deletion. Refusing to certify a model can be costly even when no useful deletion is available.

- **Tetouan.** The twofold rule removed the squared-input family on the primary seed. The program fell from 242 to 152 bits and execution from six to three units. The estimated worst RMSE was 0.729. Future RMSE fell from 0.653 to 0.460. The stricter paired rule kept the parent. In contrast, raw SC gave 0.708 and raw ridge 0.516.
- **Metro.** The two cost-saving removals on repeat seeds met e while increasing RMSE from 0.592 to 0.633 and 0.593 to 0.635. The paired rule blocked both. Primary raw ridge beat the primary unchanged SC parent here and in Seoul.
- **Coverage.** Twofold selection had nine daily errors above two fit SDs across 1,888 emitted test days counted over seeds. Ordinary MDL had eleven across 2,139. Different coverage prevents interpreting this as evidence that severe error rates improved.

[All fitted words](shift_results/words.tsv) · [Every candidate's calibration losses](shift_results/archive.tsv) · [Future candidate losses](shift_results/all_future.tsv) · [Baselines](shift_results/baselines.tsv)

## Attempts to falsify the rule

**Future behaviour exceeded the paired guarantee's assumptions.** None of 44 unshifted lossy alternatives exceeded the twofold absolute bound. Nine exceeded the corresponding bound on their *change* in MSE. This includes both selected paired removals. The projected maximum increases in Seoul and Tetouan were −0.050 and −1.065. Observed increases were −0.005 and −0.366. Both helped, by less than the mixture model required. This is direct evidence against treating the model as an unconditional certificate. [Signed comparison](shift_results/summary.txt)

With e = 0.75, twofold selection emitted six and made five removals. All six met the cap. At 1.25 it emitted twelve and made eight removals. Three were worse than the parent. No selected lossy model crossed from a passing parent to a failing model at these caps. With a 13-day within-period rotation the twofold rule abstained on all four primary control jobs. Ordinary MDL emitted one unchanged model. Rotation can preserve seasonal structure, so this is a negative control rather than a false-discovery estimate.

The preregistered 128 and 256 budgets covered the same archive. Post hoc prefix replay at 108, 112 and 120 units admitted 30, 38 and 51 candidate records respectively over the twelve unshifted jobs, versus 56 at 128. Twofold selection made four, five and six removals respectively. Budget dependence is real even though the two original caps did not separate the methods. [Tighter budgets](shift_results/tight.tsv)

**Retrospective Beijing check.** Reuse the original paid discovery paths and apply the new checks only to the original lossy choice. If it fails, revert to the original exact screen choice, which still needs confirmation. Reserve one decision plus two work units per candidate and check total work against 128. Use the last eight equal blocks of the prior screen after dropping its shortest leading remainder. The exact fallback has no new shift guarantee. This comparison is post hoc on previously seen data.

| Passed confirmation and later e = 30 | Original lossy | Absolute guard + fallback | Both guards + fallback | Exact only |
|---|---:|---:|---:|---:|
| Seed 13007, 12 jobs | 0 | 1 | 4 | 4 |
| Seed 14009, 12 jobs | 2 | 2 | 3 | 4 |
| Rotated controls, 12 jobs | 0 | 0 | 0 | 0 |

The combined guard allowed one lossy choice on each unshifted seed. It matched exact retention on the first and lost one success on the repeat. [Recorded decisions](shift_results/history.tsv) · [Reanalysis](shift_history.py)

## Replay

Use the earlier [environment and dependency pins](DISCOVERY.md) and Lean 4.16.0. Set `SAN_PAIR_ROOT` to a separate SAN checkout at `a610fe019b8f160690f7d9ad932c3b54e1f0d81c`. The replay verifies all 93 SAN source digests. From this directory run the following with a fresh destination.

```bash
nohup bash shift_verify.sh --fetch --fetch shift_repeat > shift_repeat.log 2>&1
```

For local inputs supply a directory containing `560.zip`, `492.zip`, `374.zip` and `849.zip` in place of the first fetch flag, and the Beijing outer zip in place of the second. Original data stay external. [Training-only search](shift_fit.py) · [Evaluation](shift_evaluate.py) · [Deterministic replay](shift_verify.sh)

During proof construction three list-sum goals needed explicit append and constant-list lemmas. The completed modules compile with warnings as errors. Lean and Python agreed on all 96 tolerance, budget and source/seed settings, including all abstentions and the smallest admissible k. We checked 890,820 weighted totals against all extreme points and the half-step grid, counting both scores, repeated budgets and controls. A second run reproduced all deterministic tables and decisions. The earlier [Beijing proof](DiscoveryExecution.lean) also builds cleanly after the approved case split, and the entire Beijing fit, policy and evaluation replay matched.

**Goal** — Remove terms safely as conditions change. **Where I stopped** — Historical block weights alone did not cover changes in relative error. **Clues toward a solution** — Absolute error transferred better than the margin between two models. **Likely unlock** — Independently bound within-block drift in the paired loss or measure a small number of labelled outcomes in the new environment. **Smallest discriminating experiment** — Freeze this rule and estimate that extra allowance on separate years before testing another region. Retain the original fitted program for fallback. No production default changed.
