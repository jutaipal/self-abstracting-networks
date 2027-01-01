# Conditional Layer 1 description length under drift

Research only. Base 0797d421f08894dbba4e6d88adbb01edea55df51, H-ASA 0.5.0.
The benchmark compares the current branch's SymbolicASAWorker with its ridge
warm start, SANSession and Tier0Gatekeeper. It isolates the symbolic route.
It does not compare every possible external adviser or EKI orchestration.
No default changes. The benchmark extends the real-data Wave 0 study
(optimal-wormhole-theory 892164a5) and the competing-language study. The
math-graph-neural-pilot e95acd52 and urHASA-axiom-mdl 85470fc8 heads were
checked for context. No cross-branch merge.

## Shared code and assumptions

Let A be an ordered library, R its executable recipes, t a task, j a selected
recipe, and W a regression readout. Minimize

    L(R) + sum_t(ceil(log2 |A|) + L(W_t | R,j) + L_Rice(y_t | X_t,R,j,W_t))

among screen-feasible models under the search ceiling. Training input, split,
calibration convention, target resolution, order of tasks, kernel interpreter
and H-ASA evaluator are shared. This is conditional MDL, not absolute
Kolmogorov complexity. No assumption of independent labels is needed to decode
the signed Rice residual sequence. The metric is for the point predictor.
Uncertainty calibration is evaluated separately. The general code is an upper
bound. Search is exhaustive over 255 nonempty subsets of eight proposed views,
not over programs. No theorem makes these kernels intrinsically elementary.

A math tree and a postorder graph use identical four-bit opcodes. Prefix trees
infer arity. Graphs charge a gamma node count and explicitly bounded backward
references. A mode bit selects the shorter representation. For a dictionary,
another bit chooses separate best representations or a shared graph with output
references. The ordered eight-view library takes 335 or 328 bits respectively.
All 510 library decodings and all individual round trips are checked. The
library has no free named shortcuts. The interpreter does preinstall numerical
kernels including topology, covariance and shrinkage. Replacing that machine
would change costs. Translation via the common executable representation
requires no separately fitted map. Balance.lean checks label exchange and when
a definition pays back its cost for fixed call savings. This does not prove
that either encoding is globally minimal. No hand-tuned bias against math.

Layer1 uses standardized raw sensor values, squares, positive half-spaces,
two iterations of x/(1+abs(x)), covariance-whitened radius, whitened vector
shrinkage by the estimated 95% training shell, grouped radii and topology
generators, and the concatenation of all views. Shrinkage retains the raw input
as a separate path. This is a training-background proxy without blank acquisitions.
Peeling uses 128 evenly spaced training rows, reversible reconstruction, full
topology audit and training-only generator fitting. The source program for
the recursive step is expanded twice, no special cheap recursion token.
Perturbing all post-fit sensor rows leaves training views unchanged.

## Evidence and decisions

UCI Air Quality, De Vito, doi 10.24432/C59K5F. Use the same SHA256-checked
CSV as wave_frontier. Hourly values instead of daily means. Exclude missing
sensor rows and mask missing targets separately. No reference channels as
inputs. Calendar offsets [0,115), [122,154), [161,231), [238,294), [301,389)
for fit, inner validation, screen, confirmation and test with seven-day gaps.
The inner session groups validation by week. No target from confirmation
or test in model search. Sensor calibration uses all complete fit-period inputs.
Three targets and three seeds share one site and dates. These are paired stress
checks, not independent replications. Cyclic controls shift by 168 valid rows
within each split and preserve some seasonality. No calibrated false positive
rate is inferred. The time period was explored in previous daily work.

The reference epsilon is 1.05 times first raw screen RMSE, with a grid from
0.95 to 1.2. It is a screening constraint only. Test error is not guaranteed.
Each original arm has eight searches on matched seed lists. Raw H-ASA restarts
on raw inputs and uses native structural cost plus Rice residuals. Alternative
search spends one restart per view. Native, tree, graph and shortest-code
rescoring on identical proposals isolate pricing. The initial readout code
uses gamma lengths, UTF-8 JSON feature records and binary64 coefficients and
intercept. For each comparison freeze the screen selection before scoring
confirmation. Use native gate structural costs and a conservative search count
of 352 (1408 for timed) for confirmation. Rejected candidates are diagnostic
only. The native gate is not a proof of the full code's statistical validity.

All nine unshifted pairs spent exactly 352 evaluations per arm. Shift controls
can exhaust candidates early. Median worker CPU was 1.189 versus 0.640 seconds
excluding shared preprocessing. Under 1.05 the portfolio had 0 wins, 4 ties and
5 losses by test RMSE before gating. Severe errors above one training standard
deviation numbered 8481 vs 8120 counting repeated seeds. Nominal 95% coverage
was 72.9% vs 73.9%. Mean Gaussian NLL improved to 5.49 from 5.73 despite worse
RMSE. Neither selected route passed the native gate in any pair. CO and NO2
showed uncertainty or overfit flags, NOx also failed the MDL test. No shifted
selection passed. The isolated topology proposal can help NO2 but the screen
did not identify it. Tree and graph pricing alone never changed a selection.

A secondary CPU replay used fresh seeds, rotating view order after raw.
Only worker fits and preprocessing completed by 1.5 process CPU seconds
per arm were eligible, maximum 32 fits. A final non-preemptible attempt was
discarded and charged in gross time, up to 1.921 seconds. This is a cutoff
replay, not a hard OS limit. Offline selection and audits are outside it.
Raw completed 136 and portfolio 74. Library-priced portfolio won one, tied
three and lost five. Neither arm earned acceptance. CPU timing is machine
dependent. Saved records permit exact offline replay. Do not replace defaults.

Goal — select efficient language combinations robust to temporal shifts.
Where I stopped — screen winners failed the existing rejection gates.
Clues — calibration, compute per candidate and temporal transfer dominate
the small differences between tree and graph prices.
Likely unlock — independent sites and rolling, training-only stability checks
before allocating the remaining search budget. Keep confirmation untouched.

## Replay

From the repository root, use Python 3.12, NumPy 2.3.5, pandas 2.2.3,
scikit-learn 1.8.0 and Lean 4.16. Use fresh directories for new runs.

    export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    cd benchmarks/urhasa/intrinsic
    nohup lean -DwarningAsError=true Balance.lean
    nohup python check.py > replay_checks.txt
    nohup python audit.py > replay_audit.txt
    cmp checks.txt replay_checks.txt
    cmp audit.txt replay_audit.txt
    nohup python run.py /path/to/AirQualityUCI.csv new_trial
    nohup python timed.py /path/to/AirQualityUCI.csv new_timed

The two audit scripts read the archived trial and timed directories.
For the CSV use the mirror pinned by Wave 0 at
https://raw.githubusercontent.com/reddyprasade/Machine-Learning-Problems-DataSets/d9d8bc1858a7073cf1c18799d797491e9805ea2b/Regression/AirQualityUCI.csv

## Executable compact readout sensitivity

    nohup python interactions.py
    nohup python compact.py /path/to/AirQualityUCI.csv

The latter reruns 72 symbolic searches using compiled_layer.dispatch. Its initial
replay assertion required identical sensor and label availability. With user
approval the check now admits training-period unlabelled rows and enforces
the boundary before every later split. The original fit masks are unchanged.
The executable code transmits only referenced matrices, gamma port IDs,
three-bit operation tags, binary64 coefficients, intercept and hinge knots.
A square, a self-product and a linear readout of the same algebra feature
compile identically. Only the raw regression fragment observed here is
supported. Reconstructing from independent calibration state matched every
prediction within numerical tolerance and reproduced screen and test Rice
lengths. Compact rescoring gave zero wins, three ties and six losses versus
raw by test RMSE. No selected model passed. The earlier readout tariff thus
matters but does not explain away failure. Compact output columns give gas,
seed, distinct bit strings, lengths in VIEWS order, choice, gate, test RMSE
and matched raw policy test RMSE.

Individual proposals are diagnostics only. At matching restart seed, radius
won/tied/lost 4/3/2, subtraction 0/3/6 and full topology 2/0/7 relative to
raw. Those are separate fits, not causal attribution of the added columns.
All selected raw and portfolio predictors exceeded the 1.05 screen threshold
on later observations. Keep abstention active.
