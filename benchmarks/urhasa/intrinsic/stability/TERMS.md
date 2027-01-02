# Conditional stability of an individual fitted term

Base f9fba011 on urHASA-primitive-sieve, H-ASA 0.5 symbolic route. Research only.
The CO2 replay now compares canonical JSON excluding the two timing fields.
It matched, including the original masks, native gates and metrics.

## Price

Freeze the predictor and all feature transformations. Mute one readout term by
replacing its value with its fit mean, preserving the coefficient, intercept
and every other term. For each environment and each of two chronological halves
of its reserved training tail, record signed Rice bits of the full residual
minus bits with that term muted. Each Rice code pays a four-bit parameter
header, at the same fixed response resolution. Positive means the term hurts.
No confirmation, screening or test labels enter these measurements.

For signed costs a and b in one environment, the sharp reserve for harm is
2 max(0,a,b). The allowed audit compares the term with muting it, keeping
two blocks in this environment and allowing either half to occur twice.
Its possible excesses are 0, 2a, a+b, 2b. Sum the reserves of the two
environments under independent choices. Pooling can conceal exact cancellation.
TermPrice.lean verifies necessity, sufficiency, attainability and the budget
inequality. Drift.lean verifies the alternative premium |a-b| over the
observed a+b when both alternatives retain two blocks. This second price
charges a loss of benefit even for consistently useful terms. The alternative
was introduced after observing zero harm prices in the first panel.

These are exact bounds for the specified replay problem. Summing across
terms is a conservative scoring convention for separate interventions.
It is not a bound on simultaneously removing terms without an interaction
bound. A term is a fitted readout contribution, not a causal variable. A
new environment, change in environment frequency or unseen regime lies outside
the proof. Prices use training-tail bits directly, without rescaling to
screen length. A larger tail therefore changes the effective regularization.

## Fixed-budget comparison

Four new series from arch 9.0.0 (AAA yields, VIX and WTI) and vega_datasets
0.9.0 (daily Seattle wind, 2012–15). This wind series is distinct from the
2010 hourly temperature series. See experiment.data for chronological source
fractions 35/12/14/13/12/14 percent. Each row predicts the next observation
from eight lags within the same split. Drop windows with missing data.
Rank pricing rows by median absolute adjacent lag difference, ties by time.
Split at the median rank, then halve each environment in time. This relative
definition describes the pricing sample and does not require test covariates.

The follow-up used ISLP 0.6.0 Bikeshare. Predict hourly total counts from
calendar and weather, excluding casual and registered components. Whole-day
splits with seven-day gaps. Working and nonworking days define the environments.
Evenly sample equal even counts of calibration rows per environment. This is
a same-hour estimation task. It is a separate check after the initial panel.

Both arms share exactly eight proposals with 20 ridge evaluations and four
symbolic candidates each. Raw, squares, half-spaces, iteration, radius,
whitened hyperoval subtraction, full reversible topology and their union.
Native = session model tariff plus screen Rice length as in the preceding
experiment. Add the term prices only in the experimental arms. Same screen
RMSE tolerance e = 1.05 times first raw screen RMSE, also 0.95, 1 and 1.2.
Freeze choices before the unchanged native Tier 0 gate and test diagnostics.
Same 192 candidate evaluations, not equal CPU seconds. Median fit CPU across
the first 12 runs was 0.386 s plus 0.017 s to audit all price variants.
Controls include within-split half rotations of labels, rotated environment
membership, pooled costs and no time reweighting. Serial dependence and shared
dates preclude treating seeds as independent. No predictive significance claim.

## Observations at 1.05

The first 96 real candidates gave 110 term records and zero harm reserves.
The drift price was nonzero in 86 candidates but constant across the views
on three series. Two changed wind choices worsened RMSE from 1.2573 to 1.2663.
Native and harm pricing each passed 3/12 confirmations and beat persistence
6/12 times. The three passes were on WTI, where persistence was better.
For bike counts the harm and drift prices both lost twice and tied once.
For seed 20107 the mixed program had native cost 8199 versus 8280 raw.
Its 108-bit reserve versus two raw bits reversed the choice. Its squared
cosine-of-hour term alone had excesses [11,3,-23,-18] bits. This is
environment-specific usefulness. With pooled pricing the mixed program
survived. The other terms and resulting decisions are in the JSON records.
All bike winners failed confirmation. Across the five series harm pricing
won/tied/lost 0/13/2 and drift pricing 0/11/4 versus native before gating.
No shifted native or harm winner passed. These descriptive comparisons include
rejected models. Keep native defaults. No evidence supports automatic deletion.

Goal — distinguish genuinely harmful mechanisms from useful specialization.
Where I stopped — model-level reranking penalizes the whole model when one
term fails locally. Clues — the same hour feature changed sign across calendar
contexts. Likely unlock — prospectively compare environment-specific muting,
paying for the gate and testing on new sites with frozen thresholds.

## Replay

From the repository root, use Python 3.12 and Lean 4.16 with the parent
benchmark dependencies. Input digests are in each JSON. Use new output paths.

    export PYTHONPATH=$PWD:$PWD/benchmarks/urhasa/intrinsic
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    cd benchmarks/urhasa/intrinsic/stability
    nohup python -m pip download --no-deps -d wheels arch==9.0.0 vega_datasets==0.9.0 statsmodels==0.14.5 islp==0.6.0
    nohup tar xzf stability.tar.gz
    nohup python repeat.py wheels
    nohup lean -DwarningAsError=true TermPrice.lean
    nohup lean -DwarningAsError=true Drift.lean
    nohup python mechanism.py wheels new_panel
    nohup python mechanism_report.py new_panel
    nohup python drift.py new_panel
    nohup python bikes.py wheels new_bikes
    nohup python verify_terms.py wheels

The last command replays one AAA run and checks every saved term against
all allowed audit scenarios, including shifted controls.
