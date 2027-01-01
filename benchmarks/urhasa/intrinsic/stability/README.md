# Pricing observed regime instability in Layer 1

Opt-in pilot on urHASA-primitive-sieve starting at a610fe01. No H-ASA defaults changed.
The target is a deployed primitive **in its fitted context**, including the readout.
The data do not identify intrinsic stability of an isolated operator.

## Result and limits

For a frozen predictor, let b_i be the Rice bits required on each of K equal-size
blocks from a reserved training tail. The smallest nonnegative premium on their
total that covers K draws with replacement is

    P = K max_i b_i - sum_i b_i.

Every draw costs at most the maximum. Drawing the worst block K times attains
the bound. For arbitrary rational weights, expand counts to a common denominator
and divide the upper bound by the count. For a fraction rho of adversarial
mass mixed with the original empirical distribution, the premium scales by
rho. Half price is a sensitivity analysis. The same maximum criterion for
squared-error sums gives the strict RMSE rule on equal-length blocks.
Stability.lean checks the extremum, minimality, cap and offset invariance on
natural costs. Use squared-error sums scaled to integers for the formal
error result. The Python measurements use floats. Adding a common offset lets
paired bit differences use the same premium. The unrestricted theorem exhibits
a future loss above any finite training-only forecast. Neither the shift class
nor its probability follows from training alone. Within-block changes, temporal
extrapolation and estimation noise remain outside the guarantee.

## Fixed protocol

Fresh relative to the preceding Air Quality experiment. NOAA-derived hourly
Seattle and San Francisco temperature from vega_datasets 0.9.0, weekly Mauna
Loa CO2 and monthly Nino 1+2 sea surface temperature from statsmodels 0.14.5.
Per-source SHA256 and resolutions are in each record. Use the packaged files,
without importing either package. Forecast one value from eight previous
observations. Split source time before constructing windows at 35, 47, 61,
74 and 86 percent. Split roles are fitting, inner validation, four training
price blocks, screening, confirmation and final evaluation. Drop incomplete
windows and trim up to three rows for equal price blocks. No window crosses
splits. Adjacent predictions within a split share history. Each forecast can
use actual prior measurements. This is not open-loop extrapolation.

Use the same branch H-ASA symbolic worker and Tier 0 confirmation as the parent
benchmark. Compare eight raw restarts with one attempt per view, matching seeds.
Views include raw inputs, algebra, sets, iteration, radius, whitened hyperoval
subtraction, full reversible topology, and their union. Native scoring uses
session structural tariff plus signed Rice screen bits. Mean adds intrinsic
view recipe and actual training-tail bits. Robust adds P to mean. Strict also
requires every price block RMSE within e. The cap e is 1.05 times first raw
screen RMSE with sensitivity grid 0.95, 1, 1.05, 1.2. Only P is estimated
from training alone. Selection still uses screen data. No gate or test labels
inform plans. The secondary paired analysis adds just the premium to native
view scores, either absolute or on paired differences with matching raw starts.
Paired differences require access to both fitted banks, an offline diagnostic.

First run used the parent ceiling of 352 candidates. Some workers ran out early.
Second run used distinct seeds and exactly 192 per arm, eight times 20 ridge
grid points and four proposals with zero nonlinear correlation floor on both
sides. Exact and ceiling runs therefore differ in strategy as well as seeds.
CPU replay is descriptive and stops at the first over-budget fit. It charges
the full bank setup to views and no setup to raw. Worker times exclude offline
verification, pricing and selection. It is not a hard machine limit.
One control per source per budget rotates labels by half the valid rows
within each split. This preserves cycles and strong serial structure so
passing is a warning, not an estimated false discovery rate.

## What changed

At exact budget and 1.05, robust vs raw test RMSE had 3 wins (all San Francisco,
0.4066 vs 0.4067), 7 ties and 2 losses (CO2, 0.5968 vs 0.5446).
The robust and mean selectors always agreed. Both robust and raw passed 3/12
native confirmation gates, all San Francisco. Test RMSE stayed within e in 6/12
vs 8/12. Strict abstained six times. Persistence beat both on CO2.
Native view scoring gave 7 wins and 5 ties before gating, 5/12 accepted and
9/12 within e. The two-second replay gave 6 wins and 6 ties for native views,
2 wins, 8 ties and 2 losses for robust. Median worker CPU was 1.64 versus
0.871 seconds for raw. Adding the paired premium alone to native view scoring
lost three and tied nine. Exhaustive checks of all 256 resamplings per model
agreed with the formula. There was no evidence here that the surcharge helped.

At the larger ceiling the robust selector tied ten and lost two against raw.
One shifted Seattle radius model passed confirmation, versus none for raw.
No shifted robust or raw passes occurred at exact budget. Test comparisons
include rejected candidates to expose selection failures. Repeated seeds
share dates, and the two cities share a year. Do not interpret these counts
as independent trials or deploy rejected models.

Goal — estimate future relative risk without knowing the new environment.
Where I stopped — finite observed regime mixtures, one-step forecasts only.
Clues — repeated raw choices, seasonal controls and similar view profiles
suggest most shifts affect every representation together.
Likely unlock — independent environments with repeated regimes, plus separately
validated weights for likely shifts. Do not tune on these test periods.

## Replay

From repository root with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and Lean 4.16

    export PYTHONPATH=$PWD:$PWD/benchmarks/urhasa/intrinsic
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    cd benchmarks/urhasa/intrinsic/stability
    nohup lean -DwarningAsError=true Stability.lean
    nohup tar xzf stability.tar.gz
    nohup python paired.py results exact > replay.txt
    cmp replay.txt analysis.txt
    nohup python cpu.py > cpu_replay.txt
    cmp cpu_replay.txt cpu.txt
    nohup python -m pip download --only-binary=:all: --no-deps -d wheels statsmodels==0.14.5 vega_datasets==0.9.0
    nohup python experiment.py wheels rerun_ceiling
    nohup python exact.py wheels rerun_fixed

Use the archived directory names for the audit scripts. Only timings are
intentionally machine-dependent. Raw files contain all selection indices,
per-block bits, SSE, flags, thresholds implied by the first raw screen score,
test RMSE, tail errors, NLL, coverage, candidate counts and seeds.

Run nohup python transfer.py for an assumption check. The robust choice's
future bits per observation exceeded the worst training block in 3/12 cases
at each budget, even with just one Rice header over the longer test interval.
The native view choice did so in 0/12. An observed maximum is not a universal
future bound.
