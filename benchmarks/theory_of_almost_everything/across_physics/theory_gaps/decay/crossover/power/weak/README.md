# Weak temperature effects on crossed detector schedules

1 January 2027 · [Plan](PLAN.md) · [Frozen benchmark and selector](https://github.com/jutaipal/self-abstracting-networks/commit/82356891a4b440322c8572c60694ac2bdeaa1cc0) · [Previous comparison](../refine/README.md) · [Prompt](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-weak-detector-effects.md)

[Follow-up on serial and adaptive topological peelers, the 181 weak misses and independent repetitions](adaptive/README.md)

**H-ASA recovered 779 of 960 weak effects and all 960 strong effects on new simulated outcomes.** There were no assignments in 1,344 fresh common-response controls. A check for serial dependence removed the previous FRME false alarm. None of the three measured radon crossings establishes where the temperature response originates.

## What changed

Use [decide_innovations](../../../../../../../../san/hasa/innovation_response.py) for three occupied cells of a two-by-two design. It takes the same train, screening and confirmation inputs as [decide_augmented](../../../../../../../../san/hasa/stratified_response.py), which remains available unchanged. These are H-ASA specialists. Assignment labels and the candidate interaction are supplied. The [peeler experiment](#the-topological-peeler) separately tests discovery of the product. No station name, amplitude, truth label or seed enters selection.

We compare temperature slopes between histories that share a detector or share a site. The earlier rule required especially strong evidence from 20 groups. Short periods with little temperature variation contributed as many sign decisions as informative periods. Persistent deviations could also look like repeated evidence. The new rule pools information across three development periods and estimates persistence separately on each deployment.

- Estimate lag-one correlation ρ from within-period regression residuals. Pool the lag products without crossing a deployment or split. At |ρ| ≥ 0.2, replace both measured change and temperature change by their current value minus ρ times the previous value. Each period gets a separate offset. Lags are in observation order, so irregular measurement gaps remain a limitation.
- For each history estimate a common slope across periods. The pooled slope is the weighted average of period slopes with weights equal to their centered sums of squared temperature changes. Use separate residual variances and a two-sided Welch comparison of the slopes. For new assignments require agreement of all three signs, p ≤ 2⁻¹⁶ and a residual serial diagnostic with nominal p ≥ 0.001. The latter sums Ljung–Box statistics over the comparison's six series for up to 12 lags per series.
- For an earlier assignment on histories with |ρ| > 0.5 require renewed evidence at p ≤ 0.01 in the original training direction. These cutoffs are empirical. Estimated filtering, selection on development data and remaining dependence prevent interpreting the nominal probabilities as exact error control. We did not change the four training regressions used to score predictions.

**The [FRME alarm](alarm.json)** was a simulated common slope with AR(0.97) noise on the FRME schedule, seed 164049. The two estimated lag coefficients were 0.968. A training slope gap of 0.317 became a pooled filtered gap of 0.032 (0.465 versus 0.432, nominal p = 0.0736). The serial check alone removed this call. The additions alone account for all new recoveries. This alarm was known during development.

## Matched results

Exact means that every planted component was called and no absent one was added. Each linear term contributes ±0.15 or ±0.55 per training standard deviation of temperature change on top of 0.25. The common control contains no assignment-specific term. All signs are paired within seed. Development covers the first 40%, 15% and 15% of each deployment. The final 30% evaluates forecasts, with boundary-crossing differences dropped.

| Case | Earlier exact | Revised exact | Lost exact | Spurious assignments after |
|---|---:|---:|---:|---:|
| Historical weak | 658/1,152 | 910/1,152 | 0 | 0 |
| Historical strong | 2,018/2,080 | 2,079/2,080 | 0 | 0 |
| Historical common | 4,991/4,992 | 4,992/4,992 | 0 | 0 |
| Fresh weak | 361/960 | 779/960 | 0 | 0 |
| Fresh strong | 910/960 | 960/960 | 0 | 0 |
| Fresh common | 1,344/1,344 | 1,344/1,344 | 0 | 0 |

[All calls and ablations](summary.tsv) · [Schedules](schedules.tsv) · [Conditions](conditions.tsv) · [Paired uncertainty](paired.tsv) · [Forecasts](predictions.tsv)

The 8,224 historical cases include all 30 previous ISCA recoveries, which were retained. All true components of partial historical and fresh calls were retained too. The [single remaining historical strong miss](remaining.json) was a detector effect in rotated ISCA data, seed 223018. It was previously unresolved. The peeler found it and the filtered slope difference replicated, but the remaining serial dependence was extreme (diagnostic p ≈ 10⁻⁹⁶). Its detector forecast would have improved tail MSE by 21.3%. This is a measurable cost of abstention. The test rule stays fixed.

| Fresh weak condition | Earlier exact | Revised exact |
|---|---:|---:|
| Gaussian, site, detector or both | 342/576 | 456/576 |
| AR(0.85), both | 11/192 | 132/192 |
| AR(0.97), both | 8/192 | 191/192 |
| All | 361/960 | 779/960 |

The Gaussian subset is the comparable replication of the old weak benchmark. The two persistent series add joint effects only. In these synthetic AR processes, marginal variance is fixed, so the unpredictable portion gets smaller as the lag coefficient approaches one. That can make a changing temperature signal easier to measure after filtering. The pooled gain of 43.5 percentage points has a 95% bootstrap interval of 41.1 to 45.9 points. The Gaussian gain alone was 19.8 points (16.1 to 23.4). We resampled entire seeds within schedule and generator 10,000 times (seed 42707). The 960 outcomes per strength share 576 draws and reuse the three measured designs. Intervals describe this simulation only. Zero observed errors do not guarantee zero risk on new instruments.

Weak recovery on FRME was 199 → 320/320, GALL2 113 → 315/320 and ISCA 49 → 144/320. There were 121 partial and 60 unresolved weak cases in total. Relative to the common model, mean held-out MSE savings rose by 0.72 percentage points for weak and 0.18 for strong effects. Of 484 changed weak predictions, 428 improved and 56 worsened, with a worst decrease of 9.22 points. Of 50 changed strong predictions, 46 improved and four worsened. Perfect strong identification on fresh seeds does not imply perfect prediction.

### Why ISCA still misses weak site effects

For independent unit noise and a slope difference of 0.30 divided by training temperature SD, the expected standardized shift is that difference times √I. Here I = 1/(1/S₀ + 1/S₁), with each S the sum of within-period centered sums of squares for that history. This approximation assumes known variance, a shared slope across periods per history and no further selection. Pooling the S values first differs from adding period-specific contrast information.

The [design calculation](information.tsv) gives 2.82 standard errors for the ISCA site term versus 7.38 for the detector term. The two-sided normal cutoff is 4.325, giving idealized single-test powers of 6.6% and 99.9%. Observed Gaussian weak single-effect recoveries were 6/64 and 64/64. More independent temperature variation on the earlier same-counter history would address the limiting term.

## The topological peeler

Earlier detector runs did not call the peeler. We imported [ReversibleTopologicalPeeler](../../../../../../../../san/hasa/topology.py) byte for byte from [the unified API](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/san/hasa/topology.py). Within each matched comparison, the two input coordinates are the varying assignment index and the temperature change. The training geometry uses up to 96 evenly spaced rows. We check reconstruction, reopen every peeled coordinate and check reconstruction again. With both coordinates available, the dormant-feature search tests single features, their product and absolute difference against residuals after fitting offsets and a common temperature slope within each development split. Only product recovery counts as a proposal for slope heterogeneity (budget 4, nominal alpha 0.05 per contrast).

This tests the implementation's residual product search, with the two axes given. Reopening everything means the fitted topology cannot restrict the final candidate set. There is no evidence here for a gain from manifold selection itself. The peeler's confirmation step uses the full development inputs and separate screening and confirmation periods. Its nominal probabilities may be miscalibrated under dependence or structured residuals.

| Fresh method | Exact weak /960 | Exact strong /960 | False calls /1,344 common |
|---|---:|---:|---:|
| Previous specialist | 361 | 910 | 0 |
| Peeler alone | 494 | 951 | 84 |
| Filtered peeler alone | 590 | 955 | 26 |
| Require peeler for new additions | 531 | 953 | 0 |
| Require filtered peeler for new additions | 630 | 957 | 0 |
| Direct filtered comparison with previous specialist | 779 | 960 | 0 |

[Peeler decisions](peeler.tsv) · [By noise type](peel_scores.tsv) · [Extension code](peel_full.py)

The frozen comparison included every proposed addition and a balanced subset of 612 scenarios. On that subset the peeler alone made 20/252 false calls and recovered 88/180 weak effects versus 146/180 for the primary rule. After reading those outcomes, we extended the comparison to all 3,264 scenarios and also tried applying a training-only lag filter before dormant recovery. The same reopened coordinates are used. These extra comparisons are exploratory. The full run verified the earlier sampled proposals and all decisions requiring peeler support. Raw peeler false calls included 50/384 AR controls and 17/192 rotated controls. Filtering cut these to 3 and 3, but increased mixed-noise errors from 12 to 15. The direct comparison remains the primary rule.

## Real detector moves

[Real diagnostics](real.json) · [Earlier transfers](../../results.json) · [Replacement-detector follow-up](../../followup.json)

The data are Piersanti et al., [IRON v1](https://doi.org/10.6084/m9.figshare.27292554.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reread the hash-verified [station records](../../iron.py) and compared 24-hour temperature and log radon concentration changes. The code label **source** means a station-associated response. Changes in radon concentration can have environmental or measurement origins. These data cannot establish an intrinsic radioactive decay effect or assign the earlier sealed carbon-14 result.

| Deployment | Peeler alone | Concurrent tail MSE saving vs common | Final call |
|---|---|---:|---|
| FRME | Detector | −0.011% | Unresolved |
| GALL2 | Station | +5.306% | Unresolved |
| ISCA | Neither | 0% | Unresolved |

All three calls were unchanged with earlier temperature and humidity-corrected radon. The GALL2 station model has a predictive lead on this tail, but its filtered difference changes sign across periods. The FRME site and ISCA detector contrasts have large filtered statistics but severe remaining serial dependence. The archived nine transfer comparisons, all training coefficients and the separate replacement-detector results reproduced. The GALL2 site prediction failed on a later replacement. Multiple analyses of the same record do not give independent replications.

**Goal.** Separate detector sensitivity from a site-associated temperature response. **Where I stopped.** Only three of four pairings occur in each design. Assignments change across time, and a one-lag filter leaves clear residual structure. **Clues.** ISCA lacks temperature information for the same counter at different sites. GALL2 has a short-term predictive lead without reliable transfer. **Likely unlock.** Collect contemporaneous and repeated balanced exposures with independent temperature changes and a calibrated reference. **Smallest discriminating experiment.** Observe the missing pairing, then repeat a full crossover in reversed order, reserving that repetition to challenge both attribution and additive slopes. Revisit the peeler when new interactions are unknown and independent replications can check its proposals.

## Reproduction

[Seed plan](PLAN.md) · [Benchmark](bench.py) · [Counts](tally.py) · [Power calculation](power_check.py) · [Invariants](validation.py) · [Field replay](field_replay.py) · [Checksums](CHECKSUMS)

Historical tables for [FRME](FRME_history.tsv), [GALL2](GALL2_history.tsv) and [ISCA](ISCA_history.tsv) reuse frozen previous decisions and regenerate each simulated outcome, previous forecast score and new decision. Fresh tables for [FRME](FRME_fresh.tsv), [GALL2](GALL2_fresh.tsv) and [ISCA](ISCA_fresh.tsv) recompute both methods. A “skip” in the original tables means the comparison was outside the planned subset. The full peeler table covers all fresh rows. Paired Gaussian controls consume chronological draws. Stress controls use per-assignment draws including rotations of the measured series. The paired alternatives use the same randomized errors. Rotation outcomes and overlapping observation histories are dependent. The fresh seeds are disjoint from the old simulations and reuse existing physical schedules.

Run `nohup bash replay.sh > replay.log 2>&1` here with the [parent software versions](../README.md). The [runner](replay.sh) checks pinning and keeps outputs in a new directory. Set IRON and PINNED to reuse input caches. Use `--check-only` to start from the six trial files and the three exploratory peeler outputs. We ran each experiment and then the isolated check-only replay. It reproduced the earlier leakage test, checked 11 earlier digests and matched all 19 current digests. The [new checks](validation.json) cover 72 independent least-squares calculations, label flips, role exchanges, deficient designs, 21 repeated scenarios and 18 perturbations of both outcomes and temperatures on the last split. Seventeen scores changed as expected, with all decisions unchanged. Floating-point hashes may vary with platform.
