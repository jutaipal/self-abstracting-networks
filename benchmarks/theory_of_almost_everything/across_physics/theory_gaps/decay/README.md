# Can a second measurement predict radiation?

1 January 2027 · [Plan](PLAN.md) · [Frozen H-ASA proposals](https://github.com/jutaipal/self-abstracting-networks/commit/644ab4824651bc9a0bbbf17e4fa5fc8e8c3413d9) · [Before-test audit](AUDIT.md) · [Scores](scores.json) · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-radiation-covariates.md)

**[Real detector moves and laboratory crossovers](crossover/README.md)** — three radon detector moves left the attribution unresolved. One site prediction transferred to a replacement counter. The original C-14 question remains open.

**[Forecast calibration and source–detector attribution](FORECAST.md)** — the revised forecast gate recovered 16/16 original positives, selected 0/512 fresh nulls, and abstained on the real fixed assignments. Includes the raw-channel rerun and a Lean 4 proof.

**[Six sources and a synchronized room logger](LAB.md)** — a later-year check found that temperature improved C-14 forecasts. The paired C-14 and Ra-226 residual did not pass the follow-up threshold.

**Recent ventilation status helped predict a room monitor. No tested alignment to π or √2 reliably predicted later measurements.** These are distinct questions. Room activity depends on the material reaching the sensor. A previous pulse measures the detector and the event together. Neither dataset identifies a change in the intrinsic probability that a particular nucleus decays.

The general composition hypothesis is compatible with the records. It gives no unique quantitative forecast here. The [observer proof](../attribution/README.md) allows a hidden source to move across an inaccessible interface while preserving all visible outcomes. There are no independently validated component replays in these files. Predictability by itself would also be compatible with ordinary drift, a controller responding to past readings, or the instrument.

## Data and order

Only data and measurement metadata were taken from external physics sources. [Hashes and commits](sources.json) pin the following records, along with seven upstream SAN modules.

| Data | Measurements | Available paired information |
|---|---:|---|
| [Pitchblende](https://github.com/PhyPiDAQ/EducatorsGuide/blob/53b9c2879882c1a3691a3489171602e946b04733/experiments/data/Pechblende.csv) | 10,228 events | Elapsed time and pulse height |
| [Radon decay products on a balloon](https://github.com/PhyPiDAQ/EducatorsGuide/blob/53b9c2879882c1a3691a3489171602e946b04733/experiments/data/Radon.csv) | 2,497 events | Elapsed time, pulse height and pulse shape |
| [Cs-137 lab](https://github.com/rostball/Cs-137-Counting-Statistics-Poisson-and-Gauss/tree/32d0bab25205433e51a5d65c2f753ff856147df5) | 51,028 and 122,958 counts | 1 and 10 ms bins, file order only |
| [Room monitor](https://github.com/valcarcexyz/radon-prediction/tree/4927c2d80e1620c85253cdb072e37bcc868a792b/data) | 87,970 readings | Radon concentration, temperature, humidity, pressure, total volatile organic compounds and ventilation |

The [detector guide](https://github.com/PhyPiDAQ/EducatorsGuide/blob/53b9c2879882c1a3691a3489171602e946b04733/experiments/DIY-ParticleDetector.md) documents the balloon placement and mixed source. [Room measurement protocol](https://www.mdpi.com/2227-9040/10/7/239) describes the monitor and ventilation control. The room series has one sensor ID. All state timestamps were at or before the corresponding reading. Event IDs are consecutive and event times strictly increasing. The Cs files do not establish clock continuity. No dates, sites or clock phases were invented to join different experiments. These are public retrospective data, with chronological holdouts from the same apparatus.

## Design and results

[Panel construction](panels.py) splits each record chronologically 40/15/15/30 percent for fitting, screening, confirmation and locked testing, resetting history in each. For event data, predict the log of the next gap using only earlier intervals and marks up to the start of that gap. The Cs target is the next count. For the room predict the change from the current concentration after one or six readings within 5% of the target duration. Exclude origins when the 144-step history differs from one day by over 30 minutes. This conditions evaluation on sampling regularity. Clock features use only the origin time. [Leakage checks](check.py) perturb future responses and sensors while preserving the recording schedule.

[Search](search.py) uses the existing [H-ASA director and critic](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/san/hasa/director.py) and [Tier 0 gate](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/san/hasa/gates.py). The new time-series specialists are regularized regressions on supplied lag, clock, measurement and interaction terms. This is a restricted candidate library. Director columns 16–20 are the five fractional screening gains, with reserved slots zeroed. The director trained on 36 earlier time windows and 90 synthetic episodes, then froze after two critic rounds. It and the screening challenger proposed incremental forecasts over the best screened baseline. The gate charges nine searched alternatives and four structural bits per proposal against validation residuals. This is a selection diagnostic with a shared fitting algorithm. It does not measure absolute description length.

**The stock gate admitted no specialist.** It vetoed the director's mixed room proposals despite positive confirmation gains, because their output spread was small relative to noisy responses. The same veto prevented deployment on 16/16 positive controls. Negative net confirmation bits independently rejected every proposed specialist on the event and count records. We preserved the default outcomes. The [separate sensitivity analysis](AUDIT.md) used only the positive-bit criterion and was frozen after confirmation, before scoring test outcomes. It retained the baseline in 8/8 null controls and improved 16/16 planted positive controls. That analysis does not override the default gate.

### Room results

Root mean squared error in Bq/m³. The clock baseline already has radon history. The environment group contains temperature, humidity, pressure and total VOC. The fan group uses current and past ventilation states, never a future command.

| Horizon | Test rows | History + clock | Add environment | Add fan | Add both | Director's mixed proposal |
|---|---:|---:|---:|---:|---:|---:|
| 10 min | 16,949 | 23.27 | 23.64 | 22.11 | 22.17 | 22.44 |
| 60 min | 16,459 | 124.78 | 127.16 | 114.29 | 115.02 | 116.23 |

The director's mixed proposal failed the predeclared paired-block diagnostic at both horizons (p = 0.059 and 0.119). Its mean squared error rose in the first half of both test windows. **The simplest useful contrast was the fan ablation**, a secondary comparison. It reduced error in both halves and in 14/16 and 12/16 contiguous blocks. Paired sign-flip diagnostics gave p = 0.00012 and 0.00056. Within-block circular shifts gave p = 0.00024 for each. These reference tests assume block sign symmetry or exchangeable alignment. They are sensitivity checks under serial dependence, with multiple exploratory comparisons. They cannot establish a causal effect. The two horizons share data.

[Nonoverlapping check](sensitivity.json) separated origins by at least 630 or 3,780 seconds. The corresponding clock-to-fan RMSE changes were 23.18 to 22.06 (8,500 origins) and 124.69 to 114.56 (2,391 origins). Restricting the fan inputs to statuses at least six samples old reduced the advantage substantially. The controller can react to past radon, so this does not measure the effect of switching a fan by intervention.

### Event results

Pitchblende test log-gap RMSE was 1.246 for a constant training prediction and 1.251 with history, clock and preceding height. The previous pulse height had a log-gap correlation of −0.0012 on that segment. The balloon series exhibited strong drift. The mean gap rose from 2.24 seconds in fitting to 10.60 seconds in testing. The causal trailing mean of 64 log gaps beat the fixed training mean (1.30 versus 1.94 RMSE) even though the screening period favored the fixed mean. After local centering the previous log-height correlation was −0.018. The count-file baseline RMSEs were 1.188 and 8.962 counts. No model here predicts individual nuclei or establishes that an individual event is irreducibly random.

## What if the observer moves along a number line?

[Motion test](motion.py) · [Alignment choices](motion.json) · [Lean 4 proof](Travel.lean) · [Axiom audit](proof.log)

Compare the order within nonoverlapping adjacent pairs of gaps or counts. Ties retain their position and contribute no signed score. Choose one digit stream, polarity, starting offset, direction and speed on the first 70%. The binary symbol tests whether a decimal digit is below five. The fixed menu includes fractional steps, accelerations and elapsed-time indexing for events. All choices are fixed for the final 30%. Test agreement against 4,095 independent circular shifts inside blocks of 64 paired positions. This limits sensitivity to changes in local balance.

| Series | Alignments | Fit accuracy | Test hits / informative pairs | Test accuracy | Shift p |
|---|---:|---:|---:|---:|---:|
| Pitchblende | 57,344 | 53.51% | 765 / 1,534 | 49.87% | 0.524 |
| Balloon | 57,344 | 58.14% | 194 / 374 | 51.87% | 0.266 |
| Cs 1 ms | 45,056 | 52.24% | 2,861 / 5,710 | 50.11% | 0.437 |
| Cs 10 ms | 45,056 | 50.98% | 8,826 / 17,853 | 49.44% | 0.920 |

All four Bonferroni-adjusted p values are 1. A planted accelerating √2 rule with 10% random symbol flips was recovered with its correct speed, offset and polarity, yielding 1,349/1,500 correct later predictions. Non-detection only constrains this menu and the sensitivity of these records.

Unrestricted travel can conceal all the answers. Lean proves that even a fixed alternating binary tape matches **every** binary record if the observer may start at 0 or 1 and take a step of length one or two after seeing each answer. The construction is injective from records to paths. The route itself stores the information. A useful hypothesis must supply a rule for movement before the next observation.

**Goal** — isolate a shared source of timing variations. **Where identification stops** — the two event records lack a synchronized independent monitor of apparatus state or a reference source. Room measurements cannot be retroactively paired to them. **Clue** — a moving local baseline already explains much of the apparent balloon pattern. **Likely requirement** — independently timestamped environmental and detector channels with known missing-event accounting. **Smallest discriminating test** — freeze the alignment and predictors using one existing run, predict a separately collected, synchronized run and test whether the residual follows the source or the detector when their associations change.

## Reproduction

The input records remain at their pinned sources. No external source code from the measurement repositories is needed. From this directory, with Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, mpmath 1.3.0 and Lean 4.16.0, run in order.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup python fetch.py > fetch.log 2>&1
export PYTHONPATH="$PWD/pinned"
nohup python search.py > search.log 2>&1
nohup python evaluate.py > evaluation.log 2>&1
nohup python motion.py > motion.log 2>&1
nohup python sensitivity.py > sensitivity.log 2>&1
nohup python check.py > checks.log 2>&1
nohup lean -DwarningAsError=true Travel.lean > proof.log 2>&1
sha256sum -c SHA256SUMS
```

The original acquisition used the GitHub connector. The replay script checks those same SHA-256 digests. [Director](director.json), [choices](choices.json), [synthetic controls](controls.json), [test scores](scores.json), and [sensitivity script](sensitivity.py) include the numerical diagnostics and seeds or refer to the code defining them.
