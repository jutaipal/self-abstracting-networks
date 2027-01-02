# Pricing one switch over a sum of complete branches

Base db26e989 on urHASA-primitive-sieve. Opt-in only. The primitive unit is a
frozen H-ASA symbolic term with all its input computations. Regroup selected
terms under one sum and gate its deviation from its fit mean. Outside this
group the predictor is unchanged. This construction covers readout subgraphs,
not arbitrary hidden states, and does not skip upstream evaluation. The benchmark
charges representation bits and measures search cost separately.

## Decision

SharedCost.lean checks the threshold and all-alternatives characterization.
For work budget B and error bound e first eliminate infeasible options. The
remaining best group minimizes parent payload plus membership description plus
predicate code plus joint residual code. Comparing two groupings, excess joint
residual bits must be at most the savings in payload, predicates and membership.
At the same parent and predicate, adding a branch is strictly beneficial when
its conditional reduction of joint residual bits exceeds the additional
membership bits. For k+1 identical predicates sharing saves k predicate codes,
subject to any changed description of the group and residuals. Recompute the
whole prediction. Singleton gains need not add. The result concerns the legal
candidate family, not guaranteed discovery under a restricted search.

Both gated arms retain the native parent tariff, including all terms.
0 means unchanged, 10 means permanently muted and 11 conditionally active.
For edits encode the term index (individual) or a nonempty n-bit mask
(shared, at least two terms). For conditional activation add three bits for
one of eight raw columns and one direction bit. Thresholds are fit medians,
conditional on shared fit inputs. A repeated-predicate ablation adds four bits
per additional term with the same mask and output. This isolates storage
savings. It cannot change the function. The ablation repeats the screen
tariff only. Native confirmation always uses actual deployed bits above
the common one-bit header. No source code installation cost is estimated.

## Experiment

Training, inner validation, screen, confirmation and test are separated by
group. Use plotnine 0.15.9 bundled midwest (county poverty, whole states),
diamonds (4000 sampled rows, whole carat weights), txhousing (monthly sales,
whole cities) and UCI Wine Quality red and white (sensory score, identical
input rows kept together). See shared_data.py for covariates and split seeds.
These measure transfer within each source. Texas uses same-month covariates,
not future forecasting. One midwest state per split requires county-level
inner validation within the validation state. Wine production lots and
diamond sources are unavailable. No independence claim across solver seeds.

Current symbolic H-ASA, 20 ridge plus four symbolic candidates per view.
Native evaluates eight views. Each gate search spends seven views and 24
edits (one term or group per raw column, both polarities plus muting).
The eighth native view is mixed. Its score never feeds the gate search.
When no eligible terms exist, spend the remaining budget on this native view.
shared_oracle.fixed replays that 192-evaluation fallback using the saved
eighth fit. shared.txt also records early stopping at 168 in those cases.
Some repeated masks count as work. Evaluations are not equal FLOPs.
Median search CPU in the early-stop run was 1.29 s native, 0.81 s individual
and 0.82 s shared. Native structural bits plus Rice residual bits select
parents for proposing edits. Order fit terms by contribution SD. Include
the nearest absolute-correlation neighbor and all others at correlation
magnitude at least 0.5. This is a proposal heuristic. The whole-view
ablation switches every term. Parent uncertainty is reused. Confirmation
retains the native Tier 0 gate with search count 192. Test diagnostics
include rejected proposals. Primary e is 1.05 times raw screen RMSE with
0.95, 1 and 1.2 sensitivity. Half rotations of labels within each split
are negative controls, not calibrated tests. Seeds 40111, 41213, 42323.

## Outcome

One win, eleven ties, zero losses against both native and individual by
test RMSE. Three midwest ties involved empty fitted models. Seven of twelve
shared winners met e on test versus six for each comparator. Confirmation
accepted 2 shared, 2 individual and 1 native. No rotated winner passed.
Charging duplicate predicates did not change any primary choice.
No evidence that the four saved bits themselves caused the win.

Only Texas seed 41213 selected a shared switch. Its raw parent had listings,
median price, year and annual cosine terms. Mask 0110 keeps the median and
year deviations active when annual cosine is at or below its fit median.
The bounded search scored 10550 bits and test RMSE 205.65 vs 260.97 native
and 261.45 individual. Crucially the seven-view prefix alone achieved
198.69 and failed native confirmation. Hence the improvement vs native cannot
be attributed solely to gating. The winning switch did not repeat in the
other two seeds. On three alternative overlapping city partitions with
solver seed 41213, shared lost twice and tied once vs native and lost three
times vs individual. Do not change defaults.

Post-hoc exhaustive diagnostic on the same Texas raw parent. All 11 masks
with at least two members times 17 choices plus unchanged give 188 options.
Mask 1110, active above 1104 listings, switched median, year and cosine.
It minimized screen length at 10485 bits, yielding test RMSE 187.22.
This is outside the paired budget and has no new independent confirmation.

Goal — find useful groups without enumerating every subset.
Where I stopped — readout branch proposals can miss complementary terms.
Clues — the exhaustive winner used three branches and a different predicate.
Likely unlock — fit-only interaction bounds and pruning with explicit attention
to elapsed cost. Test prospectively on new groups before claiming transfer.

## Reproduction

Use the parent Python 3.12 numerical environment and Lean 4.16.
From the repository root, save raw data outside the repository.

    export PYTHONPATH=$PWD:$PWD/benchmarks/urhasa/intrinsic
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    cd benchmarks/urhasa/intrinsic/stability
    nohup lean -DwarningAsError=true SharedCost.lean
    nohup python -m pip download --no-deps -d /tmp/gatedata plotnine==0.15.9
    nohup curl -fsSL https://archive.ics.uci.edu/static/public/186/wine+quality.zip -o /tmp/gatedata/wine.zip
    nohup python shared_trial.py /tmp/gatedata replay_joint
    nohup python shared_verify.py /tmp/gatedata replay_cities
    nohup python shared_oracle.py /tmp/gatedata

shared_verify reads archived joint, checks membership encoding for 2–10
terms and minimum scores among visited plans, and repeats Texas exactly
apart from clocks. shared_oracle refreshes oracle.json. Per-source digests,
candidate masks, scores, split counts and evaluation records are archived.
Wine source is Cortez et al., UCI Wine Quality, DOI 10.24432/C56S3T.
