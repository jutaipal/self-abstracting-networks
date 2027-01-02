# SIFT Events • 2 January 2027

This opt-in CPU side study leaves the existing overnight replication, seed schedule, data and compute allocation unchanged. It adds an interpretable time-ordered regression model alongside SIFT. It does not train the graph models or use an LLM. All histories are retrospective. No positions are taken. No future forecasts have been timestamped or published.

## Draft status • BUG-SIFT-20270102-01

The standalone CLI currently stops in a test comparing different game IDs. Do not launch this draft yet. The saved pilot.json contains results from individual model functions. The independent check.py replay and election truncation checks passed. The original overnight launcher remains unchanged and runnable.

## Run after approval and correction

From a checkout of sift-science-loop on Linux with curl, Python 3.10+ and NumPy, run

```bash
mkdir -p "$HOME/sift-runs"
out="$HOME/sift-runs/events-$(date -u +%Y%m%dT%H%M%SZ)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup nice -n 15 python3 benchmarks/sift/events/events.py "$out.json" </dev/null >"$out.log" 2>&1 &
echo "$out"
```

The output must be a new file. An optional second argument selects an existing cache of source CSVs. Otherwise the program uses temporary storage. The eight files total about 5 MB. The loader pins both repositories and checks each file against its SHA-256. A failed download or checksum ends this study with a logged error, without stopping the separate overnight run.

## What the forecast sees

The [QSS chapter archive](https://github.com/kosukeimai/qss/tree/3d6144d4c6fa29ff1fb0a7edb681490b22340bbb/PREDICTION) supplies historical Intrade state contracts, election polls and state vote shares. The observed label is whether Obama beat his major-party rival statewide, including DC where covered. This is neither the national winner nor the price at contract settlement. The tables give rounded percentages. No recorded tie occurs. Each election model uses only 2008 for fitting and 2012 for scoring. Exclude missing quotes and retain only positive Democratic trade volume. Inputs in the numerical record are price divided by 100, median poll margin in percentage points, quote day and poll count. Divide margins by ten for regression. Fit least squares with unit ridge penalty except on the intercept, then clip to [0,1]. Coverage is conditional on sufficient data. Poll midpoints plus seven days approximate publication. Real release timestamps, revisions and the effects of missing quotes remain unknown.

| Days before vote | Training / test | Price | Refit price | Polls | Simple mean | Joint |
|---|---|---|---|---|---|---|
| 28 | 44 / 28 | .05614 | .04085 | .06412 | .05021 | .03863 |
| 7 | 42 / 33 | .04939 | .04655 | .05518 | .04641 | .04028 |

Lower mean squared probability error (Brier score) is better. Both joint forecasts improved over raw prices even removing any single test state. Against refitted prices the 28-day gain reverses when Florida is excluded. The two rows cover different states and cannot measure improvement over time. States share one national election and are correlated. The findings need a new cycle. Polls and prices may incorporate the same news.

## What changes after an event

The [first 2008 presidential debate](https://www.debates.org/debate-history/2008-debates/) was on 26 September. Compare days 2–5 after with days 2–5 before. Standalone national Gallup polling in pollsUS08.csv has one midpoint per window. Obama's margin rose from zero to four percentage points. The median change in the Democratic contract was +4.225 points across 26 states with trades on both sides. Three of nine earlier comparison dates had absolute Gallup changes at least this large. Dates overlap other news, coverage changes and the poll windows may overlap the event. This is a descriptive response, not a causal attribution.

The [NFL archive](https://github.com/nflverse/nfldata/blob/1b527fd1a5d24414a8cd968e0625f1af75911b55/data/games.csv) supplies regular-season final scores. Train on 3,593 games in 1999–2017 and test on 1,612 in 2018–2025 after four games per team in season. Predict the home scoring margin. Mean absolute error fell from 11.186 to 10.558 points. Omitting home form, away form, rest differential or home site raised test error by 0.416, 0.306, 0.018 or 0.006 respectively. A within-season circular shift beat or matched the real improvement zero times in 499 shifts. The descriptive tail fraction 0.002 assumes exchangeability under rotation. The schedule and changing team strength can violate it.

In 316 eligible held-out home games decided by 1–3 points, compare a win with a loss conditional on the same four predictors. Follow the same team to its next game at either venue within the season. The adjusted difference was +1.90 points (season bootstrap 95% interval +0.15 to +4.58). Yet the fifth game before the event, excluded from the form window, gave +1.91 (−0.40 to +4.39). Adding the win flag worsened future test MAE by 0.039. The pre-existing gap undermines a momentum explanation. Eight seasons are few clusters. The estimates are exploratory, with repeated teams, scheduling effects and no randomized assignment.
