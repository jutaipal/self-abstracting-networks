# DREAM motifteach and contribution orthogonality pilot (2026-12-20)

## Question and design

Does the existing motifteach attribution profile objective improve a CNN
beyond motif initialization, and can adding a direct contribution
decorrelation objective separate the features without sacrificing prediction?
Use the unchanged motifteach code from d4dc9fd383b280e982201e0a812b8587a4ba0515.

The model has 64 canonical filters, 50 initialized from the existing
DREAM motif catalogue (including repeated and related matrices), 14 free.
Reverse-complement pairs share weights but have separate readout weights.
Width 17, smooth activation and spatial mean/smooth-max pooling across
four 20-base intervals. Additive channel contributions make deletion
of one channel's final readout an exact intervention. No nonlinear
cross-channel hidden layer here; this is deliberately a small CNN.
Both strands of all 50 motifs are passed to motifteach. The original
profile loss uses only a positive correlation gate, even for repressor
motifs. We do not modify it.

Given n sequences and vectors c_j of channel contributions, define
z_j=c_j-mean(c_j), u_j=z_j/sqrt(sum(z_j^2)+1e-8). Penalize the mean
off-diagonal (u_i^T u_j)^2 across 64 channels. This is not orthogonality
of the PWMs or a guarantee of causal or statistical independence.
A channel can reduce its penalty by shrinking its variance to zero;
report active count and amplitudes as well. It may also remove useful
correlated mechanisms. Avoid treating this as a biological theorem.

Data: original DREAM 300k training pool, fixed 4,096-row subset sampled
with seed 20261220; validation original rows 300000:301024 (1,024).
Mean/std of the 4,096 training targets for standardization. Existing
catalogue was learned using the larger 300k training dataset. Thus
random vs PWM initialization is NOT a matched-prior comparison; the
PWM-starting ablations are. No calibration from the prior DREAM work.

One warm-up epoch (AdamW .002) then one matched fine-tuning epoch
(.001, same batch order from seed 1829, 128 rows per task batch).
Torch deterministic algorithms, seed 1729. Fine-tune separate copies
of the same PWM warm-up checkpoint: task only; profile loss (lambda .2,
ramped over the epoch, thr .6, 8 of 128 training rows each batch);
contribution decorrelation (lambda 2); both. Random baseline has same
architecture and 2 epochs. No hyperparameter search. This is exploratory
and undertrained, not a leaderboard attempt. A 12k depthwise-CNN pilot
was stopped before a completed epoch as too slow; its code is preserved
as slow_depthwise_exploration.py. The actual pilot uses the simpler one
layer and 4,096 rows, not that abandoned architecture.

Before scoring, fix the first 4,096 of a previously defined 75k
confirmation cohort; random test rows 320000:322000; 2,000 uniform
private SNV pairs seed 20261220 (not the full official score).
The confirmation cohort excludes exact/RC matches to original 340k,
designed sequences and 2.5M prior keys (see pinned polish/exclusions.py);
this is SAME-assay, previously evaluated, not independent across
assays or broader homology. The 4,096-row score sample was reduced
from planned 8k, and SNVs from 5k to 2k, solely to bound inference cost
before inspecting outcomes. Paired approximate row-wise intervals
condition on the fixed models. No test targets enter training.

Falsification/controls: validation and confirm performance, private
SNV direction and correlation, contribution RMS cosine and number
with confirm SD > .01 expression units (training logs use standardized
units); centered filter vs anchor cosine/nearest catalogue index;
199 held-out label permutations (sequence-level conditional test);
circularly shift each attribution profile by 19–61 nt to preserve
local structure but break sequence-position alignment, then compare
gate hit rates at .6/.8/.9, first 5 vs all 50 motifs (both strands).
Gate hit rates are descriptive; overlapping windows are not independent.
Permutation score is conditional on trained predictions, NOT a
label-shuffled retraining test. Optional --null is implemented for
later labelled-null retraining but not run in this bounded pilot.

## Reproduction

Saved raw numerical traces, checkpoints, code and summary; no raw
sequence or expression data. Use a scratch checkout. Python 3.12,
torch==2.6.0+cpu, NumPy, SciPy, pandas, pyarrow, g++ with OpenMP.
Parent data retrieval verifies raw source hashes. The confirm exclusion
script and motifteach are pinned to their Git commits. Input hashes
in inputs_local.sha256 identify the exact local archives (npz container
bytes may vary across NumPy versions; verify cohort array hashes
in parent protocols if so).

```sh
bash fetch_inputs.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python smoke_test.py
python pilot.py --n 128 --val 128 --smoke
python pilot.py --seed 1729
g++ -O3 -fopenmp -shared -fPIC fast_predict.cpp -o fast_predict_native.so
python fast_predict.py
python score.py
```

The native scorer reproduces the PyTorch full predictions and
channel contributions on an original validation batch. Training and
evaluation are separate scripts. No code changes to motifteach itself.
