# AS001 mechanism-resolved learning dynamics

Motivation: theory/ACCESSIBLE_SIGNAL.md on formal-fog-theory.
The theorem is for diagonal quadratic gradient flow / ordered global
linear shrinkage; a finite nonlinear network need not satisfy it.
This experiment tests the predicted phenotype without asserting that
the network has a fixed diagonal learning geometry.

## Existing evidence (read-only reanalysis)
From mr001-cnn-scaling commit f8f527e39f7e035c44ca667ac70b72b1cec7d609,
mini_ag/learning_curve/cnn_epochs_41001.tsv and cnn_epochs_41002.tsv,
n_train=6000, compute.py's early-stop patience 15.
| Seed | Best val epoch | Recovered /40 | Null RMS | Final epoch | Recovered /40 | Null RMS | Max recovered any epoch | Rarest 10 ever recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|41001|8|5|.669074|23|6|1.146257|6|0|
|41002|9|4|.745380|24|6|1.155756|8|0|
IID excess MSE goes from 6.860266 to 8.378907 and from 6.918819
to 8.129482. Null RMS increases 71.3% and 55.1%. Mean null
RMS includes variation of predicted effects across clean intervention
backgrounds; these null responses can arise from approximation errors,
proxy features, finite training sequence sampling or label noise.
They are not direct proof of memorising measurement noise. The rank
metric is nominal implantation rank, not exact observed support rank.
All 40 true mechanisms are recovered by recursive exact discovery on
these datasets, demonstrating accessibility for that fixed dictionary.
Two seeds, fixed exact motif language, one CNN design and schedule.

## New predeclared diagnostic
Use unchanged mini_ag/run.py generator and MiniAG. For each fresh
seed, hold DNA sequences, true noiseless responses, train/val/test
splits, initial parameters, minibatch order, dropout masks and
strand augmentation fixed. Fit on two independent Gaussian training
label noise draws (SD2) and on noiseless labels. Shared independent
noisy validation observations, same test truth and clean motif
intervention panel. Train up to 40 epochs without early stopping.
Use validation only to identify each run's best checkpoint; all
per-epoch test measures are retrospective diagnostics, not model
selection. Predeclared seeds 54101–54104; at least two independent
noisy replicas per seed. No prior access to true motifs in neural
training; noiseless labels are a diagnostic intervention, not a
fair prediction competitor. Recursive exact score + joint ridge
control uses the same original noisy labels, 4500 discovery/6000
fit; compute separate results for each noise replicate, not just one.

For predictions f1,f2 on independent test inputs with noiseless
truth mu, conditional on input design and optimisation randomness:
 Vhat = mean((f1-f2)^2)/2 estimates label-noise-induced prediction
 variance; Bhat = mean((f1-mu)*(f2-mu)) estimates squared conditional
 bias. Their sum equals mean of the two observed squared errors
 exactly. Bhat may be negative in a finite draw; do not truncate.
On training inputs, let eps1,eps2 be independent label noise.
 Chat = mean((eps1-eps2)*(f1-f2))/2 estimates the mean covariance
 of own label noise and fitted response (Stein optimism/2).
Unlike training MSE to noise-free truth, this discriminates fitting
label noise from fitting true signal imperfectly. Positive covariance
does not necessarily imply harmful generalisation; inspect together
with test variance. Repeat paired decomposition on clean single
motif interventions; report each active effect recovery and null
RMS, and support-stratified results (actual number of train carriers,
fixed bins of ten active mechanisms). Plot along training epochs.
Primary descriptive endpoints: recovery at validation-selected epoch;
first epoch with label-noise test variance above rarest-bin squared
bias (measured in the same intervention units for that comparison);
whether any epoch recovers >=8/10 rarest effects with IID excess MSE
no greater than the validation-selected checkpoint. Report per-seed,
not p-values from treating motifs as independent. Compare noisy and
noiseless curves; if noise-free learning fails too, label-noise
memorisation cannot fully explain the failure. Design sampling
overfit is not removed by noiseless labels. A high-noise covariance
without loss of rare-feature recovery would weaken the claimed
ordering. No universal guarantee or neural causality claim.
