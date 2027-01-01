# Can other channels predict recorded decay counts?

1 January 2027 · [Six-source plan](LAB_PLAN.md) · [Later checks frozen separately](LAB_REPLICATION.md) · [2015 scores](lab_scores.json) · [2016 scores](repeat_scores.json) · [Matched-hour controls](clock_checks.json)

**Room temperature carried information about later carbon-14 counts in this instrument.** On 5,671 held-out hours in 2016, a model fitted in 2015 reduced root mean square error by 4.31% when given the environmental measurements. Adding just temperature recovered almost the same gain. Earlier carbon-14 counts did not reliably predict radium-226 after the other controls. The apparent shared residual weakened in the later year.

These statements concern recorded counts. Different source amounts, detection efficiencies and electronics can produce the same observations. Even with perfect records of a mean signal \(m_t = a_t d_t\), changing the source intensity to \(a_t q_t\) and efficiency to \(d_t / q_t\) leaves the product unchanged for any positive admissible \(q_t\). The data do not prescribe a unique factorization. The general composition theory remains compatible, without a distinctive successful prediction here. No claim about the timing of a specific nuclear transition follows from 20–30 minute bins.

## Measurements

Braden Goddard (2020), [Multi year radiation measurement data, version 1](https://doi.org/10.17632/tfcc3jk869.1), CC BY 4.0. [Acquisition and outages](https://pmc.ncbi.nlm.nih.gov/articles/PMC7306583/). [Seven published hashes](lab_hashes.json). The resulting forecasts and tests are our own transformations of these records. Only observations and acquisition metadata were used. The six instruments shared a room in Abu Dhabi. The independent environmental logger measured temperature, relative humidity and pressure approximately every ten minutes. All times below follow the recorded clocks with no timezone conversion.

| Source | Instrument | Rows in file | Count used |
|---|---|---:|---|
| Sr-90 | Geiger–Müller | 20,305 | 20 min total |
| Tl-204 | Geiger–Müller | 31,114 | 20 min total |
| C-14 | Liquid scintillation | 30,012 | 30 min total |
| Co-60 | NaI | 25,780 | Published integral, 30 min live time |
| Mn-54 | NaI | 22,686 | Published integral, 30 min live time |
| Ra-226 | Liquid scintillation | 30,709 | Integral, 30 min real time |
| Room | Environmental logger | 85,695 | Three simultaneous readings |

**Deviation from the first plan.** A draft full-spectrum import stopped at the Mn-54 row stamped 2 November 2015, 12:08:02. Two channels contained date strings. That timestamp is outside the 40-minute window at 13:00. No source cells were repaired. The independent [totals analysis](lab_totals.py) reads the provided integrals for both NaI instruments. Those totals are rounded, so sensitivity to small variations is reduced. The [raw-spectrum rerun](FORECAST.md) now provides the channel-sum comparison and the revised H-ASA forecast policy. Neither NaI instrument supplies a predictor or target for the 2016 comparison.

## What was compared

Use one reading per instrument on an hourly grid. Take the latest timestamp at or before each tick, with a maximum age of 40 minutes. Require complete 26-hour windows. For target tick \(i\) use observations only through \(i-2\), allowing for different acquisition timestamp conventions. This is a two-tick separation on the grid. The physical gap between exposures can be shorter. Missing hours stay on the grid. The target is a scaled log count deviation

\[
y_i = 10^6\left(\log N_i-\frac{1}{24}\sum_{j=2}^{25}\log N_{i-j}\right).
\]

RMSE below is in parts per million of log count. The baseline includes recent deviations, averages and daily, half-daily and weekly clock terms. [Predictors](lab_forecast.py) include channel levels and changes over 1, 5 and 23 hours. The other-source group includes recent deviations and means. Forecasts use regularized regression, training-only scaling and clipping, without half-life constants. The test perturbation check changes every channel at and after the embargoed tick and verifies that earlier features stay identical for six targets. The frozen director summary must match the [previous training run](director.json).

### Screening across six sources in 2015

Use 5 May through 23 December, after recorded instrument changes and before the December outages. The 40/15/15/30 chronological split has 2,211 fit, 814 screen, 814 confirmation and 793 test windows with histories reset at the boundaries. The Mn-54 stream misses 154 ticks and the complete-window requirement removes neighboring predictions. The common test period contains only 21 full days.

| Target | Own history and clock | Add room sensors | Add room and five other counters |
|---|---:|---:|---:|
| Sr-90 | 1,873.95 | 1,874.50 | 1,873.74 |
| Tl-204 | 2,264.39 | 2,292.08 | 2,306.05 |
| C-14 | 611.94 | 591.35 | 592.67 |
| Co-60 | 443.65 | 445.32 | 446.40 |
| Mn-54 | 1,204.44 | 1,209.91 | 1,228.15 |
| Ra-226 | 1,485.23 | 1,493.58 | 1,482.57 |

No primary comparison passed both diagnostics at 0.05/12 with improvement in each half. For C-14 the director proposed the environmental group, with +21.57 net confirmation bits. The default H-ASA gate vetoed it for effect suppression. It also vetoed all 16 planted positives on this grid. The separate positive-bit check improved 16/16 positives and retained the baseline for all 8 nulls. These are diagnostics for this specialist family. The unmodified H-ASA deployment made no discovery.

The largest of 15 [within-day correlations](lab_sync.json) of the errors after own history, clock and environment was C-14 with Ra-226, r = 0.0992, raw p = 0.0081, adjusted p = 0.121. The first-difference check gave r = 0.061, p = 0.193. Few complete days and fragmented runs weakened the shift test. After correcting the centering of simulated controls to match the observations, only 2/32 simulated shared signals passed at 0.05/15 (previously 3/32). All 15 measured pairs were unchanged. Treat this screen as hypothesis generation.

### Locked follow-up in 2016

The [second plan](LAB_REPLICATION.md) selected four tests after this screen. Keep the original 2015 fitting segment and require only C-14, Ra-226 and the room logger from 1 January through 12 December 2016. No filling across outages. This gives 5,671 forecast windows and 231 complete days. No retraining. The record is later from the same apparatus, with no new laboratory or detector assignments.

| Added predictor and target | Baseline RMSE | New RMSE | Sign-flip p | Shift p |
|---|---:|---:|---:|---:|
| Room channels for C-14 beyond history and clock | 628.70 | 601.60 | 0.00174 | 0.00024 |
| Temperature for C-14 beyond humidity, pressure, history and clock | 628.43 | 601.60 | 0.00252 | 0.00024 |
| Prior C-14 for Ra-226 beyond room, history and clock | 1,391.97 | 1,390.52 | 0.13844 | 0.03955 |

The first two contrasts share the same model. Each won 13/16 contiguous blocks, improved both halves and passed both one-sided checks at 0.05/4. Mean absolute error for the first fell from 499.01 to 480.02. The third failed. The fourth comparison, the simultaneous C-14 and Ra-226 residual correlation, declined to r = 0.0313, two-sided p = 0.0164, above the 0.0125 threshold. With first differences r = 0.0286 and p = 0.0586. The common helper's p15 field refers to the earlier 15-pair family. Use the raw p against the four-test threshold here. No reliable cross-source effect survived.

[Post-test diagnostics](lab_clock.py) added temperature alone to history and clock. For C-14 RMSE fell to 602.23, for Ra-226 to 1,372.65 from 1,409.54. Both increments beat 4,095 whole-day rotations matched on clock hour (p = 1/4,096). The latter is exploratory. These tests assess association and assume approximate exchangeability of aligned blocks. Serial dependence, gaps and controller responses are possible complications. A separate simulation on the 231-day grid rejected 1/256 independent pairs, 94/256 with shared loading 0.03, and 256/256 with loading 0.10 at 0.0125. Weak shared effects remain plausible. The smaller 32-seed test rejected 2/32 nulls and 32/32 strong positives. Seeds and numerical values are saved.

**Goal** — distinguish shared variation at the source from shared instrument response. **Where identification stops** — each source stays associated with its own instrument. **Clue** — temperature alone predicts a significant share of the predictable variation in two scintillation recordings. **Likely requirement** — a time-aligned independent calibration channel, control detector, background and live time records. **Smallest discriminating experiment** — freeze the forecasts and compare a second run with independently varied detector conditions and crossed source–detector assignments. Test whether the residual follows a source, an instrument or the room. A composition-specific claim additionally requires an advance prediction that those alternatives cannot match.

## Reproduction

Follow the [parent setup](README.md) through the frozen director stage. Run here with a single BLAS thread. The first script downloads the public versioned archive and checks all seven raw file digests. The recorded replay reproduced all seven numerical output files byte for byte.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/pinned"
nohup python lab_totals.py > totals.log 2>&1
nohup python lab_forecast.py > forecast.log 2>&1
nohup python lab_sync.py > sync.log 2>&1
nohup python lab_repeat.py > repeat.log 2>&1
nohup python lab_clock.py > clock.log 2>&1
nohup sha256sum -c LAB_CHECKSUMS
```

[2015 predictions](lab_predictions.tsv) · [2016 predictions](repeat_predictions.tsv) · [Schedule](lab_totals_meta.json) · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-radiation-covariates.md). The origin column stores the target grid tick as integer calendar seconds from 1970 without a timezone adjustment. All input features use previous ticks. Columns y, clock, aux, state and both denote the observed deviation, history with clock, added environment, added companion histories and both additions, respectively.
