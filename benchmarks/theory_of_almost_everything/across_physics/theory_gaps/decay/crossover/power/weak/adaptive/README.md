# Does a reversible topological peeler need to model time?

1 January 2027 · [Plan](PLAN.md) · [Frozen implementation](https://github.com/jutaipal/self-abstracting-networks/commit/bc806b7cca0f9c445409136c1c0e258ec1897b4d) · [Previous comparison](../README.md) · [Prompt](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-adaptive-serial-peelers.md)

**From the same observations, H-ASA and the adaptive peeler recovered 46 of the 181 missed weak cases.** The 135 remaining misses were all at ISCA. A separate simulation with 15 additional independent measurements per case recovered all 181 when combined with the single-record decisions.

## Which version to use

- [ReversibleTopologicalPeeler](../../../../../../../../../san/hasa/topology.py) is byte-identical to the previous version. Existing calls, geometry, rank scoring, thresholds and imports are unchanged.
- [SerialTopologicalPeeler and AdaptiveTopologicalPeeler](../../../../../../../../../san/hasa/serial_topology.py) are opt-in subclasses. Use the fixed version for a known one-lag noise process. Use the adaptive version for ordered series when memory is uncertain and there are enough data to estimate it. It includes white noise as a candidate. Use the existing version to reproduce previous experiments or when its assumptions fit better.
- [decide_with_peeler](../../../../../../../../../san/hasa/peeler_response.py) is the opt-in crossed-assignment specialist. It preserves the predictions and components supported by the previous H-ASA rule, adding proposals evaluated by the peeler. Both methods use the same development rows, so their evidence is dependent. The original H-ASA API remains unchanged.

The reason to adapt is statistical. Correlation between consecutive observations changes how much information an apparent pattern carries. A mandatory first-order model can misread delayed dependence. Trying several filters and reporting the strongest result would introduce an extra search. Here we choose the noise model from training residuals alone, paying for additional lag parameters. This criterion does not guarantee optimal detection.

### Algorithm

The geometry is fitted on training inputs. The new generic recovery path centers and scales candidate coordinates using training statistics, forms each linear, product or absolute-difference candidate, and estimates residual memory after removing the candidate's linear fit within training series. The fixed version uses AR(1). The adaptive version uses Yule–Walker coefficients for orders 0, 1, 2 or 4 and minimizes n log(innovation variance) + p log n. This is a Gaussian BIC approximation. It imposes a complexity penalty even when a longer filter fits training better.

Apply the same filter to candidate and response, starting afresh for each fold and each series. For example, apply the filter to the **product** of the inputs. Multiplication and temporal filtering generally do not commute. Discard the initial lag rows, then remove a separate offset. The generic peeler ranks training and screening correlations with matching signs. Only shortlisted candidates can pass the independent confirmation test. It uses a two-sided correlation t reference, sign agreement, an allowance divided by the shortlist size and a residual Ljung–Box diagnostic at nominal 0.001. Supply ordered integer series IDs per fold through the optional `series` argument to prevent crossing histories. As in the original class, accepted dimensions leave the dormant pool. Train a fresh instance for an independent deployment.

Passing the diagnostic cannot establish independence. The model assumes a stationary filter within a history, comparable measurement intervals and exogenous inputs. Gaps, drifting covariance, heavy tails and unmodeled dependence can invalidate nominal probabilities. The generic code uses Pearson correlation on innovations and changes the test as well as the noise model. A direct comparison to the original rank method therefore measures the entire change.

## Independent interaction discovery

[Raw synthetic trials](generic.tsv) · [Summary and paired tests](generic_summary.tsv) · [Without filtering](no_filter.tsv) · [Generator](generic_check.py)

Each seed supplies three independent 192-row periods after burn-in. The two inputs and residual have independent innovations and the indicated temporal law. The output adds either zero, 0.25 or 0.70 times the product. Models get both coordinates without a label naming the product. After checking reconstruction and reopening the coordinates, they search the same four candidates at nominal 0.05. False calls count **any** accepted feature under the null. Success counts recovery of the product, even if other candidates were also accepted. The 128 draws per law are paired across amplitudes and methods.

| Noise | Method | False calls /128 | Weak products /128 | Strong products /128 |
|---|---|---:|---:|---:|
| White | Original | 4 | 94 | 128 |
| White | Fixed | 3 | 97 | 128 |
| White | Adaptive | 3 | 97 | 128 |
| AR(1), coefficient 0.92 | Original | 40 | 60 | 123 |
| AR(1) | Fixed | 2 | 119 | 120 |
| AR(1) | Adaptive | 2 | 119 | 120 |
| Lag two only, coefficient 0.84 | Original | 26 | 80 | 127 |
| Lag two only | Fixed | 0 | 0 | 0 |
| Lag two only | Adaptive | 2 | 108 | 112 |

On serial noise the adaptive variant reduced null detections from 66 to 4 in 256 trials while raising weak recovery from 140 to 227. It also lost strong recoveries, falling from 250 to 232. The zero-lag [ablation](ablate_serial.py) with the same residual check rejected every serial case. The fixed AR(1) model also abstained on every lag-two case. The adaptive option restores much of that sensitivity. These trade-offs are why none replaces the existing class by default.

## The 181 target cases

This is a different task. In each two-by-two design with one missing cell, H-ASA supplies the matching histories and the specified product to test. The code fits the same geometry on up to 96 training rows and reopens both coordinates. It cannot establish a benefit from manifold selection. By coding the binary assignment +1 or −1 and multiplying it by temperature change before filtering, the sum of the two signed slopes is the original slope difference. A Welch approximation allows different variances in the two histories. Training and pooled later development periods must agree in direction. The serial diagnostic sums statistics across histories and periods. The earlier H-ASA calls pass through unchanged. A new assignment can still spoil a correct single-effect call, so all false components and lost exact calls are scored.

Unlike generic feature search, the specified product is evaluated on all three development periods and uses an explicit per-comparison budget. Neither test-period measurements nor outcomes of another intervention enter selection. On each matched pair the design information is I = S₀ S₁/(S₀ + S₁), where S is the within-fold centered temperature sum of squares accumulated by history. The strict comparison uses 2⁻¹⁶ for each candidate. If one I is below one quarter of the other, the primary sensitivity arm allows 2⁻¹² on that comparison. Only the ISCA station comparison qualified on the concurrent schedules. This increases the nominal allowance by a factor of 16 on that contrast. The earlier results and null minima were visible before freezing. New noise draws are the independent check.

[All 181 rows](targets.tsv) · [Recovery by method](misses.tsv) · [Detailed scores](scores.tsv) · [Individual conditions](by_condition.tsv)

| Method on original observations | Newly exact /181 |
|---|---:|
| H-ASA plus fixed, increased allowance | 40 |
| H-ASA plus adaptive, strict | 6 |
| H-ASA plus adaptive, increased allowance | 46 |

The 46 recoveries span 31 distinct noise draws, out of 121 represented by the 181 misses. Five recoveries were at GALL2 and 41 at ISCA. **Most of the improvement came from changing the evidence threshold.** Adaptation alone cannot explain the gain. Of the 46 revised forecasts, 28 improved and 18 worsened on the final tail.

### Information limit and added measurements

Independent Gaussian noise gives every finite observation vector positive density under both hypotheses. An acceptance region with zero null probability also has zero probability under the shifted distribution. Thus no classifier using these observations can promise both perfect recovery and zero false alarms. For the idealized known-variance slope comparison the standardized shift is 0.30 √I divided by the training temperature SD. With r independent repetitions it scales by √r. At ISCA it starts at 2.82 standard errors. The [normal reference calculation](power.tsv) illustrates the limitation before fitting filters, requiring replication or checking residuals.

In the separate repeat experiment every intervention, including controls, received 15 new simulated measurements at the same covariates. We averaged these with the original and tested that mean with the adaptive peeler. The final repeat rule keeps any term supported either by the single-record combination or by the new mean. The mean alone recovered 179 of the 181, and the union recovered all 181. This costs 16 times as many development observations and assumes stable signal and independent errors across repeats. Rotations reuse the same recorded series, so their random shifts are independent conditional on that record. No new physical measurements were acquired.

## What replicated on fresh seeds

The frozen primary choice is the union of previous H-ASA with the adaptive comparison. On **fresh** seeds the fixed union recovered one more weak case. This one-case difference and the opposite ranking on the target panel provide no clear advantage for adaptive over fixed AR(1) on these particular schedules. The independent lag-two challenge is the stronger reason to offer adaptation.

| Method on fresh simulations | Weak exact /960 | Strong exact /960 | False calls /1,344 controls |
|---|---:|---:|---:|
| Previous H-ASA | 776 | 959 | 0 |
| Original peeler alone | 452 | 951 | 80 |
| H-ASA plus fixed | 810 | 960 | 0 |
| H-ASA plus adaptive, strict | 780 | 960 | 0 |
| H-ASA plus adaptive, increased allowance | 809 | 960 | 0 |
| Adaptive on 16-measurement mean alone | 953 | 953 | 0 |
| Combined single-record and repeat evidence | 959 | 960 | 0 |

Of the 184 new weak misses, the primary method recovered 33 from 25 distinct draws. Four were recovered with the strict allowance. Exact recovery increased by 3.44 percentage points (95% paired simulation bootstrap interval 2.19 to 4.79). The primary method left 98 partial and 53 unresolved weak calls, all at ISCA. No absent component was added in single-effect trials. The [forecast comparison](forecasts.tsv) found 20 better and 13 worse test predictions among the 33 changes. The mean improvement was 0.016 percentage points of MSE saved relative to the common model across all 960 weak cases. The worst loss was 0.62 points. Identifying the correct component does not ensure a useful coefficient estimate.

With repeats, the remaining partial weak case was ISCA AR(0.85), seed 551046. The site contrast had matching signs, yet its filtered residual diagnostic (p ≈ 0.00024) failed the fixed 0.001 check. Retaining old calls matters. Simply replacing the single record with the repeat mean would lose five previously correct weak and seven previously correct strong calls.

The combined single-record method produced 825/960 weak and 960/960 strong exact calls on the target panel. In the 8,224 earlier cases, weak recovery increased from 910 to 940 of 1,152. Strong recovery remained 2,079/2,080. The old unresolved rotated ISCA case remained unresolved. No previous exact or partial true term was lost on any panel. No false call was seen in 4,992 earlier controls, 1,344 target controls or 1,344 fresh controls. Only the last set was fresh for this study. Empirical zero does not establish that the increased allowance is risk-free. The standalone generic test has different hypotheses and a different error budget.

On the new controls the adaptive model selected zero lags on 1,135/1,152 Gaussian histories and one lag on 1,138/1,152 AR(1) histories. For the rotated real residuals it selected two or four lags on 497/576 histories. The model can change its noise assumption without selecting whichever answer gives the smallest test probability.

## Real observations and remaining uncertainty

The [physical replay](measurements.json) uses the same verified Piersanti et al. [IRON radon records](https://doi.org/10.6084/m9.figshare.27292554.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither new version nor the combined rule assigned an origin at FRME, GALL2 or ISCA. Earlier temperature and humidity-corrected radon gave the same conclusion. The nine transfer comparisons and training coefficients reproduced. The known FRME simulated alarm remained suppressed. In the real concurrent comparisons, the adaptive version selected orders up to four but still left substantial dependence in every pair. **Source** in the code means station. Nothing here identifies intrinsic variation in nuclear decay.

**Goal.** Locate the cause of a temperature response with minimal additional measurement. **Where I stopped.** The scheduled ISCA site comparison remains information-poor. The real residuals violate the short stationary noise models. **Clues.** Lag choice helps in a controlled delayed-noise challenge, while more observations have a much larger effect on ISCA. **Likely unlock.** Independent periods with more variation in temperature on the sparse same-detector history and calibrated simultaneous reference measurements. **Smallest discriminating experiment.** Repeat that matched comparison across counterbalanced periods with a reserved period to check the noise model and the direction of the slope. A full crossover with the missing pairing would separately challenge additivity. The minimum physical sample size remains unknown.

## Reproduction and scope

Run `nohup bash replay.sh > replay.log 2>&1` in this directory with the [original environment](../../README.md). The [runner](replay.sh) isolates imports and reuses pinned dependencies, raw input hashes, previous numerical digests and the original topology digest. Set PINNED and IRON to use local caches. With `--check-only` it takes the nine detector trial tables as input and reruns the scoring, generic simulations, ablation and physical audit. Numerical files may vary by platform.

- [Detector generator and decision paths](run_panels.py) use the [specified seeds](PLAN.md). The new panel adds 200,000 to the previous seeds. Each extra measurement adds a further j × 1,000,000 to preserve both planted signs. Inference never sees the seed or the truth. Within a trial, all filters reset between deployments and between the 40%, 15% and 15% development portions. The final 30% serves only for forecast scores. A repeat changes the choice of model while retaining the original training coefficients, which isolates the selection effect.
- [Scores](score_panels.py) keep errors, partial recoveries and abstentions separate. The three measured schedules are fixed. Simulated alternatives share errors within seed. [Bootstrap intervals](uncertainty.tsv) resample complete draws within each schedule and generator, 10,000 times with seed 24129. This cannot estimate generalization to new instruments. [Lag orders](orders.tsv) count the shared deployment once per control. The raw column is the unchanged peeler on the earlier residual product search. The fixed and adaptive columns are the prespecified contrast, so direct differences also reflect different tests and thresholds.
- [Integrity checks](audit_panels.py) exercise label reversal, role exchange, singular support, interleaved independent histories, exact agreement with direct lag formulas, repeat generation and held-tail perturbations. [Older controls](older.py) are an additional retrospective check after freezing. [Digests](CHECKSUMS) cover the numerical outputs.

| Cohort | FRME | GALL2 | ISCA |
|---|---|---|---|
| Earlier records | [Rows](FRME_older.tsv) | [Rows](GALL2_older.tsv) | [Rows](ISCA_older.tsv) |
| Target panel | [Rows](FRME_archive.tsv) | [Rows](GALL2_archive.tsv) | [Rows](ISCA_archive.tsv) |
| Fresh simulations | [Rows](FRME_fresh.tsv) | [Rows](GALL2_fresh.tsv) | [Rows](ISCA_fresh.tsv) |

The earlier and target panels reuse archived decisions. The target replay checks the previous prediction scores against regenerated outcomes. Fresh decisions are computed from scratch. The [generic product experiment](generic_check.py) is separate from all detector seeds. None of the test arms changes the legacy implementation.

The isolated check-only replay regenerated the generic trials, ablation, summary tables and real comparisons. All 21 numerical digests matched after verifying the 19 prior panel digests, the 11 earlier checks and the unchanged original peeler.
