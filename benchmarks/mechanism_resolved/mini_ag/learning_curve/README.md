# MR001 mini AG: learning curve and compute to set point

Two questions the original single-size MR001 comparison could not answer:
1. Is the CNN's failure to recover rare motifs a capability limit, or is it data-limited?
2. How much compute does each method need to reach a fixed quality bar?

Both scripts import `../run.py` unchanged (generator, feature matrix, `MiniAG`, `fit`, `predict`).

## Setup

`lc.py` draws one larger pool per seed, so these are new datasets, not the original 6000-sequence ones:
validation = first 1500, test = next 2000, training = nested prefixes of the rest (1500 to 48000).
Discovery fits on the first 75% of the training set, as in `run.py` (4500 of 6000). The CNN epoch cap
scales with training size so small `n` still gets comparable gradient steps. Seeds 41001 and 41002, CPU.

## Learning curve (`mr001_learning_curve.tsv`)

Functional recovery is out of 40 active motifs, per seed; excess MSE is the mean of the two seeds.

| n train | recursive64 /40 | recursive64 excess | mini_ag /40 | mini_ag excess |
|---|---|---|---|---|
| 1500 | 37, 37 | 0.82 | 1, 1 | 10.47 |
| 3000 | 40, 40 | 0.22 | 2, 2 | 8.66 |
| 6000 | 40, 40 | 0.10 | 5, 4 | 6.89 |
| 12000 | 40, 40 | 0.06 | 14, 14 | 4.27 |
| 24000 | 40, 40 | 0.03 | 33, 39 | 1.24 |
| 48000 | 40, 40 | 0.02 | 39, 39 | 0.37 |

The CNN does recover the rare motifs, given about 16x more data: the MR001 result is a sample-efficiency
gap, not an architectural inability. Recursive discovery reaches full recovery at 3000 sequences and keeps
a lower excess MSE and a lower null-control response (RMS 0.05 vs 0.27 at 48000) at every size tested.
`one_pass64` plateaus near 27 to 32 motifs at every size: one pass is capability-limited, not data-limited.

## Compute to set point (`compute.py`, `compute_SEED.tsv`, `cnn_epochs_SEED.tsv`)

Set points, measured on the held-out test set and the intervention panel, never used for selection:
`S_func` = 38 of 40 motifs functionally recovered; `S_mse` = excess MSE at or below 1.0 (noise variance 4).

FLOPs count multiplies and adds alike. CNN cost is measured per sequence with torch `FlopCounterMode`
(2.91e6 forward, 8.42e6 forward+backward) times sequences times epochs, plus per-epoch validation;
elementwise ops (BatchNorm, GELU, softmax) and optimiser updates are not counted, so the CNN figure is a
floor. Feature-method cost is counted analytically from the same code paths: k-mer hashing, `bank()`
scoring and ridge rounds, and the 4-alpha ridge selection. The CNN arm here allows up to
`max(60, 30*6000/n)` epochs with early stopping after 15 epochs without validation improvement, so its
epoch counts differ from `lc.py`; feature-method rows reproduce `lc.py` exactly.

Cheapest run of each method that reaches each set point:

| method | train FLOPs to S_func | train FLOPs to S_mse | inference FLOPs per sequence |
|---|---|---|---|
| recursive64 | 1.6e8 (n=3000) | 8.1e7 (n=1500) | 3.8e3 |
| one_pass64 | never (max 32/40) | 5.3e8 (n=12000) | 3.8e3 |
| mini_ag | 4.0e12 (n=24000) | 3.7e12 (n=48000) | 5.8e6 |

Recursive discovery reaches `S_func` with about 2.6e4 times less training compute than the CNN and `S_mse`
with about 4.6e4 times less, and its abstraction evaluates for about 1.5e3 times fewer FLOPs per sequence.
Most of that gap is the data requirement, not the per-sequence cost: the CNN cannot reach either set point
at any epoch count below 24000 sequences. `cnn_epochs_SEED.tsv` has the per-epoch trace of cumulative
FLOPs against both metrics, for anyone wanting a different set point.

## What this does and does not test

`recursive64` is recursive discovery plus ridge, with no abstraction or revision step, so this measures
features-first, not self-abstraction. MR001 plants exact 7-mers, which matches the exact-k-mer dictionary;
a misspecified generator (PWM-sampled variants, spacing and orientation rules, interactions) is the
necessary next test. Two seeds only. The CNN is not regularised or width-tuned for small `n`.
