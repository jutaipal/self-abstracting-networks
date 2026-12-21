# Motifteach follow-up: residual attribution and conditional orthogonal readout

2026-12-21 · Parent: dream-motifteach-pilot (8f992de25d7c6d463cf0eaf12bfb9213f27e2b69).
Hypothesis: ordinary nucleotide-dependent attribution matches fool
winner-per-window teaching, and decorrelating existing biological channels
directly needlessly damages predictive signal.

This study uses the exact frozen 50-motif/14-free-filter DREAM checkpoint
`pwm_1729.pt` (Git blob 47d6409b571b05406163ae38853071f5ca9d7a86);
no CNN filters were trained or altered. No changes to motifteach.
The baseline CNN was trained on 4,096 sequences for only two epochs.
This is a diagnostic and a new readout, not a test of a newly trained
motifteach objective or a leaderboard attempt.

## 1. Base-conditioned null exposes a failure in the teaching gate

The original teaching criterion matches a centred attribution window
to the best centred PWM profile of the observed bases.
Test this correlation gate using analytic input-times-gradient from
the saved CNN. The NumPy implementation reproduces native forward
predictions/contributions and passes 24 finite-difference checks.

For each attribution a_i(t) estimate training-only mean m(t,b) and
standard deviation s(t,b) conditional on position t and observed base b.
Let z_i(t) = (a_i(t)-m(t,b))/s(t,b). The naive null shifts a_i by a
random 19--61 bases; the stronger null shifts z_i and reconstructs
m(t,b)+s(t,b)*z_i(t+shift), preserving the current sequence's
base-and-position mean and variance approximately, as well as residual
local dependence. Moments have a fixed small SD floor. These are
approximate nulls; exchangeability and actual regulatory inactivity
are not established.

Select background and calibration subsets of 384 unique rows each
from the original 300k training pool using seed 20261221.
Use the original validation first 512 rows for this audit. No labels
are read by gate.py. At correlation threshold 0.6, the percentages of
windows passing are:

| Profile | Original gate |
|---|---:|
| Actual | 99.64% |
| Naive shift | 29.04% |
| Base-conditioned shift | 99.76% |

The original gate is essentially unable to distinguish true attribution
from this strong sequence-dependent null for this checkpoint. This
is not proof that every match is false or that it applies to every CNN.

## 2. Residual attribution recovers motif-specific enrichment

Compare correlation to the *residual* profile z instead of a. Require
sequence PWM score in the top 1% of observed training-window scores
for that orientation; use the catalogue's sign for correlation.
The rank cutoff is an empirical strong-match definition, not a binding
p-value. Calibrate a single maximum over all eligible motif/window
matches against a base-conditional shifted calibration cohort, using
order statistic ceil((n+1)*.95). These are approximate sequence-level
false-positive targets under the conditional null, not biological FDR.

Evaluate on rows 300512:301024, the other half of the original validation.
For raw and residual gates use identical normalisation data, shifts,
sequence inputs and criteria, but fit separate thresholds on training.

| Gate | Actual sequences passing | Shifted null | Actual minus null |
|---|---:|---:|---:|
| Raw, strong PWM and sign | 6.45% | 6.05% | +0.39 pp |
| Residual, all signed motifs | 15.04% | 4.88% | +10.16 pp |
| Residual, top 5% score and sign | 40.23% | 4.30% | +35.94 pp |
| Residual, top 1% score and sign | 41.41% | 3.32% | +38.09 pp |

For the final row the correlation threshold was 0.75003, 205 actual-only
and 10 null-only of 512 sequences; nominal paired rowwise 95% difference
interval 33.54--42.63 percentage points. For the matched raw gate
interval -0.82--1.60 pp. These descriptive intervals do not account for
homology or choice of a null design. Only 1.07% of all windows pass
the residual strong-PWM gate, making dense teaching much less likely.

Active falsification: permute columns in each canonical PWM independently
(seeds 661,662,663), preserving width, column composition and information,
then construct reverse complements. Re-estimate sequence cutoffs and
calibrate null thresholds independently for each whole decoy bank.
All three decoy banks still have nontrivial actual match rates
(16.80%,16.21%,22.66%, vs conditional null 2.93%,3.13%,4.49%), so
a substantial portion of enrichment is NOT specific to PWM order.
The real bank gives 41.41% vs 3.32%. Three decoys do not provide a
motif-level FDR estimate. Note residual gate real-bank output was
reproduced exactly with the same seed, independently of the matched
raw comparison and decoy audit.

## 3. Separate predictive increments without moving the filters

Let C be the 64 per-channel contribution vectors on the training inputs.
Standardise columns using training means and SDs. Define the training
metric G = X^T X/n. Greedy orthogonal matching pursuit (OMP) selects each
feature with the greatest absolute projection of the remaining label
residual and Gram-Schmidt residualises it against selected directions.
The normalized directions B satisfy B^T G B = I; the coefficients are
B^T X^T(y-mean(y))/n. With all available directions the method is
algebraically equivalent to OLS on the same span. The implementation
checks this identity numerically and train Gram error < 5.65e-13.
Orthogonal increments are linear combinations of channel contributions,
not orthogonal biological motifs. The frozen convolutional filters are
untouched. No forced global decorrelation or channel suppression.

Fit on the same original 4096 rows (seed 20261220, verified checkpoint
index hash). Use 1024 original validation rows to select ridge strength
from [0,.0001,.001,.01,.1,1,10] or OMP/PCA rank (0 through 64).
Score the next 4,096 of the previously defined 75k confirmation cohort
(rows 4096:8192, distinct from the earlier CNN pilot's first 4096),
and additional original random test rows 322000:324000. The old cohort
was also used by the PWM-polishing study, so this is not blind
prospective evaluation. Exact/RC overlap checks with the original
training/validation and between test samples passed; broader sequence
homology/same-assay dependencies remain. No SNV metric in this study.

| Model | Confirmation MSE | Confirmation r² |
|---|---:|---:|
| Frozen CNN | 4.815296 | .153301 |
| Affine | 4.663551 | .153301 |
| Ridge (64 channels) | 3.978016 | .277153 |
| PCA/OLS (64 directions) | 3.979927 | .276847 |
| OMP (16 directions) | 4.030611 | .267510 |

Ridge has the best holdout accuracy; OMP retains 96.52% of ridge r²
using one quarter of the original dimensions, not an accuracy gain
over ridge. Independent secondary random r²: .14248 frozen, .24678
ridge, .22438 OMP. Confirmation RMS cosine decreases from .51590
for the original channel contributions to .02115 for the selected
OMP increments (training orthogonality is by construction; holdout
orthogonality is empirical). This does not show causality or uniquely
identify original motifs. MSE improvement OMP vs frozen -0.78469
(nominal paired rowwise 95% interval -0.89288 to -0.67649).
The improvement mainly diagnoses the undertrained readout. All fits
use the same known catalogue derived from the larger 300k training pool.

Label permutation control: rerun ridge and OMP with 19 independently
permuted train and validation label sets, including rank/tuning.
Retain genuine same-assay confirmation outcomes. No permuted
fit attains actual r² (maximum .14270 ridge, .02575 OMP; min MSE
5.35862 and 5.46429 respectively; 10/19 OMP fits select rank zero).
Empirical p=.05 for each at this coarse resolution. This is not a
full-pipeline permutation test because the catalogue and frozen CNN
contain real prior task information. In particular chance alignment
with a label-informed feature can yield nonzero r² at negligible
prediction amplitude.

## Reproduce

Python 3.12, NumPy 2.3.5 and SciPy 1.17.0; no torch required
for this study. Use a scratch checkout. Prepare sibling
`motifteach_pilot` using its pinned fetch_inputs.sh (same input hashes).
Compile the archived fast forward in that directory. Motifteach motif
conversion is pinned by the parent fetch script. All local processes run
under nohup; run commands in sequence.

```sh
cd ../motifteach_pilot
nohup bash fetch_inputs.sh > fetch.log 2>&1
nohup g++ -O3 -fopenmp -shared -fPIC fast_predict.cpp -o fast_predict_native.so
cd ../motifteach_followup
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
nohup python -u frozen.py > test.log 2>&1
nohup python -u gate.py > gate.log 2>&1
nohup python -u readout.py > readout.log 2>&1
nohup python -u residual_gate.py > residual_gate.log 2>&1
nohup python -u decoy_gate.py > decoy_gate.log 2>&1
```

Set DREAM_MOTIFTEACH_PILOT if the parent data/checkpoint directory is
elsewhere. Checkpoint loading is restricted to the pinned, hash-verified
archive's three permitted constructors; no general PyTorch pickle loading.
The original correlation gate is reproduced to normalization tolerance;
analytic gradients use mathematical softplus, with the same forward as
the archived model at these weights. No raw data or row-level label
predictions are redistributed. Fitted readout and gate parameters, all
reported numerical results, protocol and training permutation outcomes
are included.

## Next

Integrate the residual gate into a differentiable teacher only after
matching it to independently verified motif perturbation effects. Use
stop-gradient gating and sign-aware target profiles, preserving base
effects in the task path rather than penalizing them. Test a converged
CNN with matched initialization, loss weights and compute, compare
ridge vs conditional readout, calibrate gate on held-out training
sequences and validate on new sequence families or independent assay.
Current tests establish gate enrichment and compact readout, NOT
predictive improvement due to residual teaching.
