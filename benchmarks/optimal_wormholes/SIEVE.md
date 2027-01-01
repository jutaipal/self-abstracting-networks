# Wave 0 on real instruments and a reversible primitive sieve

**Start with inexpensive competing representations. Refit after each withdrawal, check the combination on later blocks and keep a route back.** Six SC fits found the same screening choice as 64 fits in all nine initial target and seed combinations. This reproduced the screening decision, including a bad decision on future data. Recent reference calibration made a much larger difference for nitrogen oxides than full topological peeling.

[Initial protocol](SIEVE_PROTOCOL.md) · [Lean break-even rule](PeelingPrice.lean) · [Pre-search value and ordering](SieveOption.lean) · [Measurements](sieve_results/) · [Reproduction](#reproduction)

## Instrument calibration

We used S. De Vito's [UCI Air Quality data](https://doi.org/10.24432/C59K5F), a field deployment in Italy with five metal-oxide channels and a co-located reference analyser. See [De Vito et al., Sensors and Actuators B 129, 2008](https://www.sciencedirect.com/science/article/pii/S0925400507007691). This is a research benchmark. The original data stay external.

The [pinned mirror](https://github.com/reddyprasade/Machine-Learning-Problems-DataSets/blob/d9d8bc1858a7073cf1c18799d797491e9805ea2b/Regression/AirQualityUCI.csv) contains 9,357 consecutive hourly rows from 10 March 2004 through 4 April 2005. The UCI summary lists 9,358 instances. We used the file timestamps. An [alternative mirror](https://github.com/Gauhar1107/AirQualityUCI/blob/d70df7ffa54eb3f4b4110b34bdf90842fca241fe/AirQualityUCI.csv) shifts columns at 09:00 on 30 September 2004 by concatenating a missing value with the time field. The pinned record has the missing CO reference in its own field. We made no manual substitutions.

[Wave 0](sieve_wave.py) ingests each entire day as a 24 × 8 matrix containing the five sensor channels, temperature, relative humidity and absolute humidity. The raw array is read-only. We exclude two partial days and 32 days with missing inputs, leaving **357 complete blocks**. The endpoints are separate daily means over at least 18 available hourly reference readings. Missing values are marked −200. Neither the date, the reference channels nor their availability indicators enter the predictors. This is retrospective estimation after a day ends.

| Endpoint | Fit | Screen | Confirm | Test |
|---|---:|---:|---:|---:|
| CO | 114 | 34 | 47 | 78 |
| NOx | 124 | 31 | 48 | 81 |
| NO₂ | 124 | 31 | 48 | 81 |

The calendar split uses seven-day gaps. Fit ends in August 2004, confirmation ends in December and testing starts in January 2005. Sensor features use all complete training days, with no targets supplied to feature generation. SC groups its internal splits by seven-day spans. Eligibility varies by endpoint. The total of the four columns excludes the gaps. The [manifest](sieve_results/manifest.tsv) records exclusions, available hours, dates and sensor hashes. Hashes are unique among complete days. Changing post-fit inputs leaves fitted geometry and training features identical. There is one physical site. Dates can remain correlated and solver seeds reuse measurements.

### Frozen results

RMSE on the last period at the primary seed 1223. Units differ by row. The ridge and Extra Trees controls see channel means, standard deviations, maxima and minima. The affine control uses the nominal sensor alone. The raw SC control sees the eight means. Every optional block transformation uses the same complete source.

| Endpoint | Affine | Ridge | Extra Trees | Raw SC | SC with all six | Confirmed sieve |
|---|---:|---:|---:|---:|---:|---:|
| CO, mg/m³ | 0.444 | **0.312** | 0.337 | 0.678 | 0.562 | 0.678 |
| NOx, ppb | 201.1 | 193.0 | 209.8 | **176.8** | 193.0 | **176.8** |
| NO₂, µg/m³ | 87.1 | **49.5** | 52.2 | 54.2 | 56.3 | 54.2 |

The selector kept raw SC on these three tasks. Across seeds 1223, 1429 and 1601, it kept one addition, the Fourier view for CO at seed 1601. It passed both code and error checks on confirmation, then lost 58 bits on test. RMSE rose from 0.374 to 0.555. No optional family was promoted in 12 shifted-reference controls. These rotate whole daily responses by 7, 14, 21 or 28 eligible positions within each period, preserving order apart from the wrap and missing dates. They check additional selections against raw SC. They cannot establish a false-positive rate for independent sensors.

[Comparators, bias, upper-tail RMSE and large misses](sieve_results/comparators.tsv) · [SC terms](sieve_results/terms.json) · [CO](sieve_results/CO_pred.tsv) · [NOx](sieve_results/NOx_pred.tsv) · [NO₂](sieve_results/NO2_pred.tsv)

### Why calibration failed

For NOx, the [reference mean](sieve_results/periods.tsv) rose from 126.6 ppb in fit to 401.2 in confirmation, then fell to 317.0 in test. Raw SC's test bias was −160.9 ppb. All 81 eligible test days exceeded one fit standard deviation of error. This distribution shift could include seasonality, instrument changes or other factors. The study does not identify which.

Two follow-ups after looking at the first panel help interpret the result.

- Feeding the complete 192-value waveform directly to SC gave RMSE 0.461, 209.6 and 48.8 in the same row order. Eight training principal components gave 0.351, 202.6 and 51.7. Preserving within-day shape helped two endpoints and worsened NOx. [All seeds](sieve_results/shape.tsv).
- Reusing confirmation as a later labelled calibration set changes the information budget. At seed 1223, an offset correction alone reduced NOx RMSE to 104.5. Refitting SC on the latest 48 reference days gave **44.0**. The other two seeds gave 39.5 and 45.0. Ridge fitted on all development days gave **43.1**. The recent constant alone gave 146.1. For CO a recent refit was worse than the initial fit in one of three seeds. This diagnosis uses the same final period and requires prospective confirmation. [Recalibration results](sieve_results/recalibration.tsv).

## Comparing loading strategies

Each optional family is a batch transformation. Q squares standardised means. H supplies a covariance-standardised radius and excess over its training 95th percentile. No instrument blanks were available, so this is a descriptive shell. L supplies local absolute peaks and first-difference peaks. F supplies non-DC Fourier peaks and their share of spectral norm. G uses SAN's reversible peeler to group coordinates and returns group radii. T reuses the grouping, computes topology and generates features. The cached and independent full paths gave identical groups and features. The observed [geometry](sieve_results/geometry.json) was one seven-coordinate hollow shell with absolute humidity dormant. Raw means remain available.

For every candidate, fit the real [Semantic Composer](https://github.com/jutaipal/self-abstracting-networks/blob/41801dd5bbe041eac103088316e57b7ab75698a1/san/visionary/semantic_composer.py) on the fit interval. Rank by screen description length, then RMSE, subset size and mask. Require strict improvement in both description length and MSE on confirmation against raw SC. The offline evaluation computes all 64 fits. The [policy replay](sieve_search.py) sees only the screen results it requests, and confirmation after selecting. The separate [six-fit implementation](sieve_fast.py) actually runs without the full topological calculation.

| Schedule | Fits per run | Best screen length, of 9 | Same subset, of 9 | Total excess screen bits |
|---|---:|---:|---:|---:|
| One-at-a-time forward | 7 | 8 | 8 | 6 |
| Sequential backward | 7–8 | 7 | 6 | 5 |
| All, then individual withdrawals | 8 | 5 | 5 | 23 |
| Alternating halves and subdivisions | 8 | 9 | 9 | 0 |
| Orthogonal novelty first | 7 | 9 | 8 | 0 |
| Cumulative layers | 8 | 6 | 6 | 20 |
| Shortest macro programs | 8 | 9 | 9 | 0 |
| Shortest expanded expressions | 8 | 8 | 8 | 9 |
| All subsets without T | 32 | 9 | 9 | 0 |
| All subsets | 64 | 9 | 9 | 0 |
| Post hoc raw plus five separate non-T trials | 6 | 9 | 9 | 0 |

The eight-fit methods have a common ceiling. Forward and backward use a fixed order. Orthogonality uses the unexplained training feature energy after projection and must construct every family to order them. Halving probes alternating subsets with limited subdivision and no monotonicity guarantee. The layers are a fixed cumulative schedule, not a complete production H-ASA run. See [paths](sieve_results/policies.tsv), [comparison](sieve_results/comparison.tsv) and [timing estimates](sieve_results/policy_times.tsv). Estimated schedule times sum median measured work for each distinct family and fit with shared dependencies charged once. They exclude scheduling overhead except for the orthogonality ranking. Direct six-fit elapsed medians were 94 and 73 ms. The six-fit result is retrospective, and the screen winner need not minimise future error.

### Is a primitive short?

The screening code is conditional on shared training data, deterministic solver, seed and a fixed library. For each target we round the reference and prediction to multiples of 0.01 mg/m³ for CO or 0.1 in the corresponding nitrogen units. Zigzag-encode the integer residuals, choose a Rice code with a four-bit parameter header, and add the primitive description. The raw RMSE comparisons use unrounded values. This is a code for reference readings given sensor blocks. It does not encode the sensor stream itself.

- The main code lists sorted family tokens, one continuation bit and three index bits per family, with one final stop bit. The alternate six-bit mask has the same cost for every subset.
- The [prefix expression code](sieve_results/language.tsv) counts five bits per head of known arity plus list framing. It is a small illustrative language inspired by symbolic expressions. Operators including FFT, Peel and Homology are supplied. Renaming one of these as a built-in changes the prior.
- The weights variant adds an eight-bit term count, a binary64 intercept, three-bit term tags, eight-bit indices, binary64 weights and thresholds to the macro code. We reconstruct the numerical outputs from those terms. This checks the price of transmitting SC parameters given the standardised feature bank. It still assumes shared feature-generation machinery and is not a standalone instrument codec.

The macro code proposed four optional sets in nine screens. The longer expression language proposed none. The six-bit mask proposed seven. This sensitivity rules out treating one language as intrinsic. For cost-aware order, use short descriptions as a prior, charge the actual cost of new dependencies and revise the ordering after each observation.

## Withdrawal, recombination and recovery

The analogy to [Yamanaka's factor-withdrawal experiment](https://www.nobelprize.org/uploads/2018/06/yamanaka-lecture.pdf) is limited to screening combinations. Here the operational question is which optional families can be omitted while remaining within 1% of the full-library RMSE, including any improvement. The software always retains raw means.

One-shot withdrawal marks each family necessary if its individual removal exceeds the cap. Refit the union of those marked necessary. That union violated the screen cap twice and lost 23.9% in one NOx test. Refitting after each proposed deletion instead reached the exhaustive minimum **size** in all nine initial cases with 192 visits versus 576. The smallest common screen set was **Q, H, L and F**. It met the cap on all nine confirmation and test cases. [Withdrawal audit](sieve_results/withdrawal.tsv).

The common set met the test cap in only **21/24** further runs, with a worst increase of 8.9%. Adaptive deletion met it in 21/24, or **22/24** with a separate confirmation fallback. The latter still lost 13.6% in its worst case. The adaptive paths used 515 of 1,536 possible fits. These exploratory seeds (3001, 3163, 3319, 3461, 3613, 3761, 3911, 4057) vary the SC splits at the same acquisition site. [Fresh panel](sieve_results/fresh.tsv) · [Live deletion paths](sieve_results/adaptive.tsv) · [Refitted subsets](sieve_results/queries.tsv).

## When full peeling pays

From an already funded, accurate incumbent, let $K$ be the extra fixed description and decision, fitting and verification cost in equivalent bits. Let $d$ be the per-use saving after additional deployment charges. All units are integers after scaling. For known costs, [Lean proves](PeelingPrice.lean) that a strictly profitable deployment requires $d>0$ and

$$N \ge \lfloor K/d \rfloor+1.$$

The error bound must hold and remaining work must cover setup plus all uses. If incremental use costs work, that also supplies an upper bound on $N$. Equal cost keeps the incumbent.

**Before fitting**, the new loss is unknown. [SieveOption](SieveOption.lean) proves for any specified conditional weights that the expected saving from retaining cheaper feasible outputs must exceed the whole search charge. That charge includes every rejection. Neither this result nor the experiment supplies a universal law for the weights. If a valid lower bound on every possible completed code and its work already exceeds the incumbent, the whole group can be skipped. Otherwise two indistinguishable first passes can demand opposite decisions. Code length or orthogonality alone cannot resolve them.

For two fixed-price trials where success ends the search, try A before B precisely when its weighted success per cost is larger, assuming positive prices. Shared setup invalidates this shortcut. A separate Lean witness has two mutually orthogonal coordinates, both individually uncorrelated with their product, which together recover it exactly. The empirical screen found no pair satisfying our specific singleton-blindness test of more than 1% joint MSE improvement with neither singleton improving. The witness establishes possibility.

[18 audited theorems](sieve_results/axioms.txt) · [9,216 horizon checks and 5,760 price and budget cases](sieve_results/grid_check.txt). The latter use integer hypothetical quotes and a loose lower bound of one bit per residual plus the known header and program. They isolate pricing with the error constraint assumed satisfied. Of 2,738 safe skips, 2,160 exceeded the budget and 578 were affordable but could not win even at the floor. These are scenarios on repeated rows.

### Actual incremental bill

Compare all five cheaper families against adding T. Eight of the first nine test RMSEs were identical, and one worsened. No upgrade passed the primary confirmation checks. In the subsequent 24 jobs, four had lower RMSE, two saved code bits before charging time, and one passed both earlier screens. For NO₂ at seed 3163, RMSE went from 53.51 to 49.13 and 10 bits were saved. The perfect hindsight ceiling over the 24 decisions with rejection allowed was only 11 bits.

| Geometry policy | Elapsed seconds, two runs | Net bits before time | Break-even value of time, bits/s |
|---|---:|---:|---:|
| Recompute per job | 12.152 / 7.070 | 10 | 0.823 / 1.414 |
| Reuse across 24 jobs | 1.445 / 1.600 | 10 | 6.920 / 6.252 |

These are incremental CPU wall times from cached fast groups, including feature generation, new SC fits and the acceptance checks on all jobs. Each mode produced the same decisions. Shared geometry is valid because the same label-free fit dates and instrument inputs serve every target and seed. The accounting treats each seed as a separate experimental job. It cannot convert repeated fits of the same data into additional independent scientific evidence. At a price above the corresponding threshold this batch loses. A positive saving in one job does not justify running the full stage by default. [Measured ledger](sieve_results/paid.tsv) · [Repeat](sieve_results/repeat_paid.tsv).

## Reproduction

Use Lean 4.16.0, Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. From `benchmarks/optimal_wormholes` set `SAN_SC_ROOT` to a separate absolute SAN checkout at `41801dd5bbe041eac103088316e57b7ab75698a1`. The implementation hashes and exact external CSV digest are checked. The data reader rejects a different file. For a local copy replace `--fetch` with the path to the unmodified pinned CSV.

```bash
nohup bash verify_sieve.sh --fetch sieve_check audit > audit.log 2>&1
nohup bash verify_sieve.sh --fetch sieve_run full > replay.log 2>&1
```

The audit checks the saved schedules, price grid, and 201 primary prediction vectors against the reference. Full mode regenerates all models. Use fresh output directories. The numerical computations matched in two runs on this machine. Timings are reported separately and will vary.

**Goal** — Learn the entry rule for full topology on new instruments. **Where I stopped** — A single station cannot separate seasonal changes from instrument changes, and new seeds do not supply new deployment histories. **Clues toward a solution** — A cheap feature bank often sufficed. A later labelled calibration period had a larger effect than adding topology for nitrogen oxides. **Likely unlock** — Estimate the conditional value of recalibration and topology on distinct acquisition sites and price both interventions. **Smallest discriminating experiment** — Freeze that decision on one station, then test the same rule at a second station with independent reference measurements, including a matched no-recalibration control.
