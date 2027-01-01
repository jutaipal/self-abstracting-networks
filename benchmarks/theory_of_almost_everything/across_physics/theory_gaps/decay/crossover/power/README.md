# Why did H-ASA miss the planted temperature responses?

1 January 2027 · [Frozen plan](PLAN.md) · [Frozen selector and benchmark](https://github.com/jutaipal/self-abstracting-networks/commit/07de1724e7fb8c1d57be386891fbaaed979a7a21) · [Original field study](../README.md) · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-crossing-sensitivity.md)

**[ISCA follow-up](refine/README.md)** recovered the 30 strong misses below and retained accepted chronological calls. The final ISCA challenge reached 366/384. All real moves remained unresolved.

**Exact recovery on fresh simulated outcomes rose from 107 to 258 of 288 strong cases and from 10 to 156 of 288 weak cases. Neither rule assigned an origin in 864 fresh common-response controls. All three real moves remain unresolved.**

## What failed

[Gate replay](trace_gate.py) · [1,344 component decisions](trace.tsv) · [Sign audit](sign_audit.py) · [Flagged cases](positive_flag.tsv)

The original 672 trials reproduced the old decisions and net bits. In the 192 strong single-effect cases the fit was usually informative. The gate accepted 88. Among the 104 misses, the following breakdown counts each miss once.

| First obstacle | Cases | What the check measured |
|---|---:|---|
| Positive-sign diagnostic | 77 | More than 60% of sufficiently positive residuals received a nonpositive predicted correction. Two also triggered the validation gap. |
| Validation gap alone after spread and noisy negative-sign diagnostics | 8 | Absolute error increased from screening to confirmation beyond the permitted gap. |
| Block test, sometimes with other checks | 18 | Paired improvement varied across calendar-ordered blocks. |
| Insufficient net bits | 1 | The reduction in prediction error failed to pay for the proposal. |

The conditional-mean exception in the [legacy gate](../../../../../../../san/hasa/forecast.py) can reconsider suppressed spread alongside noisy negative signs. The positive-sign flag prevents that reconsideration. A conditional mean near zero can predict the average correctly while individual measurements scatter to either side of it. Among the 57,796 sign disagreements in those 77 cases, 34,487 had zero temperature change and 47,049 had a correction smaller than 0.05 residual standard deviations. Counts overlap. When I replayed the conditional-mean checks despite this flag, 55 of those 77 cleared them without any extra veto. Simply reconsidering the positive flag would still miss many effects.

The second obstacle is the assignment schedule. The two comparisons have different effective sample sizes. On ISCA the earlier location contributed 78 training, 23 screening and 22 confirmation observations. The other two edges contributed 248 and 273 confirmation observations. Some calendar blocks carry almost no information on a given contrast. At weak amplitude, 89 of 192 single effects failed MDL first, including every ISCA site effect. There is a genuine information limit here.

## What changed

[New H-ASA specialist](../../../../../../../san/hasa/crossed_response.py). Use `decide_matched(train, screen, confirm)` on three observed edges of a two-by-two assignment. Existing `decide` and the general forecast gate remain available and unchanged. The mapping from station to source index is supplied. This specialization tests a fixed additive family.

For an observation on pair (i,j), suppose the temperature slope is μ + aᵢ + bⱼ. Compare the two slopes with the same j to isolate a₀ − a₁. Exchange indices to isolate b₀ − b₁. This removes the shared term algebraically. It cannot establish whether the common slope belongs to either component.

1. On each of the two relevant edges estimate the slope with a separate intercept. Write S₀ and S₁ for sums of squared centered temperature changes. For a contrast d estimated in that split, the excess squared loss when imposing contrast c is I(d − c)², where I = S₀ S₁ / (S₀ + S₁). This follows by minimizing S₀u² + S₁v² subject to u − v = d − c.
2. Fix c on training. Compare c against zero separately on screening and confirmation. Profile the two intercepts and shared nuisance slope identically under either constraint. Require a positive improvement on both and summed Gaussian savings above 9.322 bits (the four-candidate first-round Kraft cost plus one structural bit). This tests stability of the contrast. Forecasts of later outcomes still use the same four training-only regressions in both methods.
3. For the prespecified zero-contrast null, pair 12, 4 and 4 contiguous blocks by relative order in the two histories across the three development splits. Test the absolute sum of I times the local contrast against all block sign flips. Charge both signs and include ties. Constant blocks contribute zero. The frozen cutoff is 2⁻¹⁴ per contrast. There is no fitted direction in this two-sided statistic. This check shares development observations with the predictive comparison. Their probabilities are never multiplied.

The sign test is exact conditional on independent sign symmetry of the block contributions. With correlated histories and different calendar periods, its p-values are diagnostics. Under the assumptions a union bound for two prespecified contrasts is 2⁻¹³ per design. The code length is a selection criterion, with no general error guarantee for correlated samples.

## Paired sensitivity

[Generator and evaluator](benchmark.py) · [Original seeds](original.tsv) · [Fresh seeds](fresh.tsv) · [Stress controls](nulls.tsv) · [Paired summaries](summary.json)

Both selectors used identical measured temperature schedules and the original 40/15/15/30 split within each assignment. Only the responses are simulated. Each entry below counts exact recovery out of 96, including both components when both were present.

| Planted | Amplitude | Original seeds, legacy → matched | Fresh seeds, legacy → matched |
|---|---:|---:|---:|
| Site | 0.55 | 28 → 83 | 31 → 81 |
| Detector | 0.55 | 60 → 96 | 60 → 96 |
| Both | 0.55 | 13 → 83 | 16 → 81 |
| Site | 0.15 | 4 → 46 | 6 → 42 |
| Detector | 0.15 | 4 → 84 | 4 → 76 |
| Both | 0.15 | 1 → 43 | 0 → 38 |

All 30 strong fresh misses involved the short ISCA site history. These are 15 paired seeds, each reused for site-only and joint effects. None of the 32 weak site-only cases at ISCA was recovered. One old weak site-only success on fresh seeds was lost. Paired two-sided sign tests on gains versus losses by condition give p ≤ 2.84 × 10⁻¹⁰ before six-test correction. They describe independent noise draws conditional on these schedules. Counts across conditions reuse noise, and three locations supply little evidence of generalization to other experiments.

The matched method made 471 selections including partial calls on the 576 fresh positive trials. Every selected predictor reduced error on the final tail relative to the common slope. Including abstentions, the mean relative test MSE reduction rose from 10.28% to 14.81% on strong cases and from 0.054% to 0.974% on weak cases. Two weak selections on the original seeds increased test error by 0.24% and 0.08%. A correct component label does not guarantee a useful prediction.

### False attribution and ablations

Both methods returned zero false assignments on the original 96 common-only trials and the 96 fresh ones. Both also returned zero on all 768 additional trials, 192 each with Gaussian, persistent AR(1), Student t or circularly shifted real fluctuations. Rotations preserve the order within each edge and split up to wraparound, and break the original alignment with temperature. No absent component was added on any of the 384 fresh single-effect trials. Separate calls share the simulated noise within a seed. The zero count is an empirical comparison on these designs.

| Rule | Fresh strong exact / 288 | Fresh weak exact / 288 | Additional null assignments / 768 |
|---|---:|---:|---:|
| Legacy forecast gate | 107 | 10 | 0 |
| Replicated cost saving alone | 288 | 170 | 6 |
| Block evidence alone | 258 | 186 | 1 |
| Both requirements | 258 | 156 | 0 |

The six errors with cost savings alone comprised four persistent and two rotated controls. The blocks-only error occurred under heavy-tailed noise. Removing either check would raise observed false positives. Neither screen addresses an arbitrary change in the environment or the calibration of one deployment.

## Real assignments

[Field rerun](field.py) · [Coefficients, diagnostics and held-out comparisons](field.json) · [Original deployment transfers](../results.json)

Both rules abstained on all nine combinations of move and temperature definition. The earlier frozen transfer diagnostics and training coefficients reproduced exactly. No measurements were added. The transfer test predicts an unseen assignment from two completed histories, whereas the H-ASA test predicts later observations of the same assignments. These are retrospective analyses of the [IRON data](https://doi.org/10.6084/m9.figshare.27292554.v1), Piersanti et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Move | Site net bits | Site block p | Detector net bits | Detector block p |
|---|---:|---:|---:|---:|
| FRME | −9.31 | 0.857 | +9.65 | 0.114 |
| GALL2 | +73.28 | 0.000216 | −11.16 | 0.589 |
| ISCA | −4.71 | 0.918 | +2.19 | 0.102 |

For GALL2 the concurrent site contrast had the same sign in all three periods. The two-sided block result missed 0.0000610. The common, site-only and detector-only RMSEs on the last 30% were 0.40027, 0.38951 and 0.39053. Adding a site term to the detector model improved RMSE by only 0.50% (held-out block p = 0.437). The [later instrument check](../followup.json) had already found that transferring the old GALL2 response to its next counter hurt prediction. This remains a lead with inconsistent transfer.

**Goal.** Identify which component carries the temperature dependence. **Where I stopped.** The real records lack randomized assignments or the same sealed C-14 sample tested with multiple counters. Even the radon site effect can be mimicked by time, transport or detector recalibration. **Clues.** The GALL2 site contrast repeated, but varied substantially in size. Sparse history reduced sensitivity at ISCA. **Likely unlock.** Collect repeated, balanced crossings with independently measured temperatures, a reference and enough temperature variation on both sides. **Smallest discriminating experiment.** Observe the missing fourth pairing in a two-by-two crossover and repeat the full set in randomized order. Test the additive prediction on a held-out repeat, with independent checks of counter response. A station effect would still leave intrinsic decay unresolved.

## Reproduction and checks

Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. From this folder use `nohup bash replay.sh > replay.log 2>&1`. The [runner](replay.sh) fetches and verifies the pinned inputs or uses local copies at `IRON` and `PINNED`, following the [parent instructions](../README.md). A clean run reproduced all [seven numerical files](NUMERIC) byte for byte. Floating-point differences between environments may affect hashes. Under the same Python path in the runner, [arithmetic.py](arithmetic.py) passed 37 sign-tail checks and 96 comparisons against constrained least squares.

**Leakage check resolved.** The [corrected test](verify.py) compares all four decisions and all four evidence values after replacing the held-out outcomes, checks coefficients and diagnostics, and independently recomputes both gains for each outcome vector. The earlier test incorrectly included the first gain among the invariant fields. [All 54 seed replays, 37 tail checks and 24 sets of invariance checks](verified.json) passed with runtime warnings treated as errors. All seven archived numerical digests were unchanged. Run `nohup python -Werror::RuntimeWarning "$power/verify.py"` in the runner's output directory with its Python path and inputs.
