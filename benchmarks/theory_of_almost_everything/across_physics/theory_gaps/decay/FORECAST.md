# Can H-ASA tell what changed?

1 January 2027 · [Plan](FORECAST_PLAN.md) · [Failure and revision](GATE_REVISION.md) · [Lab archive and acquisition](LAB.md) · [Raw rerun](verified/lab_scores.json) · [Lean proof](Crossing.lean)

**H-ASA can recover a predictive signal while its origin remains unidentified.** The revised forecast gate accepted the carbon-14 environmental proposal and all 16 original planted signals. On the six actual source–detector pairs, source-only and detector-only regressions made identical predictions on all 4,758 held-out readings. The comparison is about measured counts. It cannot assign the effect to an intrinsic change in nuclear decay, gravity, composition, or a particular instrument mechanism.

## Reader and simulation corrections

[Reader](lab_data.py) · [Schedule](verified/lab_metadata.json) · [Predictions](verified/lab_predictions.tsv) · [Independent audit](verified/audit.json)

We used the seven SHA-256-verified files from Braden Goddard, [Multi year radiation measurement data v1](https://doi.org/10.17632/tfcc3jk869.1), CC BY 4.0. The acquisition mask is fixed before channel conversion. The malformed 12:08:02 record on 2 November 2015 falls outside the prior 40-minute window for 13:00. Eligible malformed records still cause an error. No imputation or source edits. An independent timestamp selection and integer CSV parser agreed on all 11,030 selected 2,048-channel sums.

| Monitor | Selected spectra | Sums different from file integral | History + clock RMSE, published → channel sums |
|---|---:|---:|---:|
| Co-60 | 5,592 | 0 | 443.65 → 443.65 |
| Mn-54 | 5,438 | 5,438 | 1,204.44 → 312.31 |

Reconstructing Mn-54 counts changed the target itself. The RMSE change in log parts per million measures sensitivity to the observation precision. It does not quantify a model improvement. No primary contrast passed both diagnostics across the 12 original comparisons. The C-14 environmental RMSE of 591.35 versus 611.94 with clock and history persisted. The [later-year predictions](repeat_predictions.tsv), [2016 scores](repeat_scores.json) and [clock controls](clock_checks.json) reproduced byte for byte. The later-year 4.31% RMSE reduction on 5,671 readings is a forecast result from the same apparatus.

The historical 2015 control generator passed a series × day × hour tensor to a routine expecting day × hour. [Corrected controls](lab_sync.py) now separate the series before subtracting daily means. With the same 32 seeds, the 15-pair-adjusted shared-signal detection count changed from 3 to 2, with 0 false positives before and after. All measured correlations and first differences stayed identical within each version of the inputs ([comparison](verified/centering_audit.json)). This supersedes the historical control count in the frozen [follow-up plan](LAB_REPLICATION.md). With 21 complete days, fragmented blocks and whole-day rotations, this check had little sensitivity. The 2016 controls already centered the two series individually.

## The forecast decision

[H-ASA conditional-mean gate](../../../../../san/hasa/forecast.py) · [Gate decisions](verified/gate_replay.json) · [Fresh paired seeds](verified/fresh.tsv)

For a conditional mean m with E[y−m | m] = 0, Var(y) = Var(m) + Var(y−m). A good forecast can have little spread relative to noisy observations. The old spread veto rejected every original positive. A first attempt failed on a second diagnostic, the sign of an individual noisy negative outcome. Both original flags remain available for audit.

Use `ForecastGatekeeper` for squared-error conditional means. The upstream pinned `Tier0Gatekeeper` remains the strict policy for effect reconstruction and historical replay. The new class is passed as `gate_type` in [the paired evaluation](forecast_test.py). Both share the frozen 126-episode director, screening challenger and rules for selection costs. The correction applies when the spread flag, alone or with its non-hard negative sign diagnostic, is the only obstacle. It keeps all other vetoes. It requires positive net confirmation bits, positive screen gain, confirmation gain in each half, slope between 0.5 and 1.5, and at least 16 cases of each forecast sign with correct average direction and reduced squared loss on both sides. The paired 16-block sign-flip p must pay the same Kraft selection budget as the candidate. This is a diagnostic under serial dependence. Exact calibration requires independent sign-symmetric block gains. No held-out test outcomes enter the decision.

| Case | Original selections | Revised selections | Held-out improvements under revision |
|---|---:|---:|---:|
| Original linear and product positives | 0/16 | 16/16 | 16/16 |
| Original nulls | 0/8 | 0/8 | 0/8 |
| Lab grid, raw channels, positives | 0/16 | 16/16 | 16/16 |
| Lab grid, raw channels, nulls | 0/8 | 0/8 | 0/8 |
| New nulls, 128 each of Gaussian, persistent, heavy-tailed and real covariates with random outcomes | 0/512 | 0/512 | 0/512 |
| Fresh linear, loading 0.55 | 0/64 | 64/64 | 64/64 |
| Fresh product, loading 0.55 | 0/64 | 62/64 | 62/64 |
| Fresh linear, loading 0.15 | 0/64 | 0/64 | 0/64 |

The published-integral grid gave the same control counts as the raw grid, using the same seeds. Do not pool them. Seeds 322021 and 322022 retained the screen-to-confirmation overfit veto (MAE gaps 0.0547 and 0.0606). No threshold was adjusted on these results. Zero extra observed false selections is a finite test result. No universal guarantee follows, especially for novel dependence or adaptive reuse of confirmation. On the 12 observational tasks the only changed selection was C-14, from history to the environmental proposal (+21.57 net bits). This is retrospective. The outcomes were known before revising the gate.

## Identification requires crossed assignments

[Attribution specialist](../../../../../san/hasa/source_detector.py) · [Simulation](crossing_test.py) · [All predictions by seed](verified/crossings.tsv) · [Axiom audit](verified/crossing.log)

Consider responses to a covariate with slope aᵢ + bⱼ for source i and detector j. With fixed assignments every pair can transfer an arbitrary offset between its two terms. The detector and source columns coincide. The observed design has rank 6, versus 11 required for six sources and six counters. The [real-data audit](audit_crossing.py) fits the two alternatives on first-segment temperature changes and compares predictions on the later segment. Maximum absolute prediction difference was zero. H-ASA abstained.

Lean 4 proves for integer coefficients that connecting sources via shared detectors and observing each detector identifies the coefficients up to one common offset. One calibrated reference removes it. These are exact algebraic statements. Applying them to noisy regressions also needs variation in the covariate, stable additive responses and appropriate treatment of shared disturbances. A common slope cannot be assigned to one component merely by crossing.

The specialist receives assignment IDs and a candidate family. It ranks possible cyclic reassignments by design rank. Shifts 0 through 5 give ranks 6, 11, 10, 9, 10 and 11 when combined with the original assignment. It selects shift 1 by tie-break. Simulation uses shifts 0, 1 and 3 in fitting, screen and confirmation, then 2, 4 and 5 for new assignment edges. It checks each component with the forecast gate against a model already containing the other. The assignment families were supplied. The director did not invent the experiment.

Responses are simulated from a common slope, indexed slopes and independent noise of unit standard deviation. Covariate values use the real hourly temperature differences. Slopes are centered and standardized within each six-unit family. The 64 seeds are paired across cases. Simulated measurements sharing an hour stay together. All fixed-assignment trials abstained.

| Simulated terms | Correct at 0.55 | Correct at 0.15 | Weak-case failure |
|---|---:|---:|---|
| Source only | 64/64 | 15/64 | 49 abstentions |
| Detector only | 64/64 | 18/64 | 46 abstentions |
| Both | 64/64 | 7/64 | 38 abstentions, 19 partial calls |
| Only a common response | 64/64 abstentions | Same control | No component selected |

The original gate identified none of the 192 stronger component cases. Under the revision the stronger selected models beat the common-only predictor on unseen assignment edges in all 192 cases. Mean test MSE dropped from 1.45 to 1.00 for either single component and from 1.91 to 1.01 for joint effects. At weak loadings a single-component call may omit a second effect. Effects that depend on a specific pairing, drift, nonrandom allocation and interference remain open alternatives.

**Smallest discriminating data.** A second compatible detector assignment connecting the existing pairs would identify relative effects under the model. The archive contains different detector technologies, so a real test should use compatible instruments, a calibrated reference and a separate held-out assignment. Repeated observations of the same pairing cannot replace that comparison.

## Reproduce

From this directory use the [original software versions](README.md) and run `nohup bash replay_forecast.sh > replay.log 2>&1`. The [script](replay_forecast.sh) uses the frozen upstream dependencies and this branch’s two H-ASA modules, writes a new output directory, runs the Lean check and compares [12 numerical and proof files](verified/NUMERIC_CHECKS). [Nine regression tests](verified/guard_checks.log) include bad-cell rejection, preservation of unrelated vetoes, reversal of the two labels and lack of excitation. [Seed replay](verified/audit.json) also checked perturbations of held-out labels. [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-radiation-forecast-gate.md).
