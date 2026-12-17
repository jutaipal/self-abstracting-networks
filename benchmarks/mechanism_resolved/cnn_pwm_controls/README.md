# PWM mechanism recovery and actual compute — seed 42006

17 December 2026. Original protocol c6f10f5; source dd8caeb.
Initial results and longer-control protocol 8a6150f; long source
55acbfe; lookup protocol 61921a8; lookup source ef87cb7.
All three local Python programs completed. Initial and long-control
source Git blobs verified against the repository. Local lookup
source blob fb368dfc8d04a95435ee6a6d1583569c6c007f15.
Run from this directory:
PYTHONPATH=../revisable_pooling python cnn_pwm_pilot.py 42006
PYTHONPATH=../revisable_pooling python long_control.py 42006
PYTHONPATH=../revisable_pooling python lookup_inference.py

Same MR004 data generation except gamma=0, hence additive
context-specific PWM truth (96 motifs, 84 active motifs, 113 active
motif-context effects, 12 null motifs). One dataset and random
network initialization. The model receives the correct broad
architectural language: 96 length-nine reverse-complement
convolutions with sigmoid/max pooling and context-specific
linear head. The seeded CNN has exactly the same architecture
as random CNN. Functional recovery is a matched-insertion
mean signed effect ratio in [.5,1.5], not identification of
distinct physical binding sites or neural internal representations.

| Method | Recovered /113 | Rarest /28 | Test excess MSE | Train excess MSE | Train noise tracking | Null insertion MSE | Fit sec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random CNN 24 |2|0|3.778885|3.551491|.170320|1.144698|9.039|
| Random CNN 48 |4|0|3.591909|2.814870|.458732|1.155457|18.056|
| Random CNN 96 |4|0|3.591909|2.814870|.458732|1.155457|37.517|
| Random CNN 192 |4|0|3.591909|2.814870|.458732|1.155457|74.238|
| Seeded CNN 24 |23|0|2.188084|1.813631|.274461|.769274|9.679|
| Frozen seed affinity |23|0|2.358846|2.089369|.126257|.799253|.935|
| Supported pooling |44|1|1.236529|.942488|.342374|.380982|1.445|
| Oracle PWM |105|24|.159400|.124463|.121223|.281676|.129|

All CNN rows use best validation checkpoint by the corresponding
budget. Long replay at 24 reproduces the initial random model
exactly. Its best epoch is 46 for budgets 48,96,192. Final epoch
validation noisy MSE is 7.960844,7.731226,7.940762,8.867535
at 24,48,96,192; best is 7.561773 at epoch46. Time to epoch46
17.233s. Thus extending training does not improve validation-selected
prediction beyond epoch46. Actual selected CNN noise tracking
is .458732, vs .342374 pooled, and .121223 oracle. Noise tracking
is E[(prediction-truth)*(label-truth)] on the indicated split.
This directly measures alignment of fitted deviations with the
realized noise (not just the usual train/test gap). Test tracking
.016753 for selected CNN and .050623 pooled. The selected CNN
also has higher test-train excess error gap (.7770 vs .2940).
The late validation deterioration is consistent with overfitting
or training instability; final epoch training error was not logged,
so it does not independently establish increased noise memorization
at epoch192. At 24 epochs the random CNN has LOWER noise tracking
than pooled and is largely underfitting. Do not generalize the
noise comparison to all architectures or epochs.

Quartile recovery counts (denominators 28,30,27,28):
random 24: 2,0,0,0; random 48/96/192: 4,0,0,0;
seeded: 17,6,0,0; frozen: 16,6,1,0; pooled: 24,14,5,1;
oracle: 28,29,24,24. Rarest quartile skill .046265 (long CNN),
.234452 (pooled), .907912 (oracle). Pooled recovers eleven times
as many effects as the validation-selected long CNN, test excess
MSE is 65.6% lower; training is 12.5x shorter than the 48-epoch
budget and 51.4x shorter than 192. The oracle reveals that neither
learned method has solved rare-mechanism recovery. The seeded CNN
shows initialization helps within the same architecture at 24,
not that end-to-end fine-tuning necessarily hurts.

## Actual executable representation

The naive sparse Python motif scan is slow. The compiled rolling
9mer encoder and sorted dictionary of 320 canonical word keys
reproduces the SAME pooled predictor across all 2000 test sequences
(max absolute discrepancy 8.177e-7, test excess 1.236529).
Two uint64 membership masks per key preserve overlapping groups;
directly sum context-specific active-group coefficients.

Median milliseconds per batch (nine interleaved timing blocks):

| Batch | Compiled pooled lookup | Original sparse | CNN from raw integer codes | CNN preconverted tensor |
|---:|---:|---:|---:|---:|
|1|.007930|5.524668|.132151|.081278|
|256|.476451|7.386716|2.889555|2.724477|
|1024|2.055157|11.989828|27.598664|26.889549|

At batch256 compiled model is 6.06x faster than raw CNN path
and 5.72x faster than preconverted CNN path. At 1024 13.43x
and 13.08x. Stored lookup arrays and double coefficients 7952
bytes; CNN float32 weights 14984 bytes, excluding activations,
library/code/metadata and process memory. Actual single-machine
CPU timing; compiled C single-thread, PyTorch two threads,
CNN timing uses randomly initialized network of the identical
architecture (timing only, not prediction accuracy), large-batch
forward is not chunked in this separate microbenchmark. No GPU
measurement or tuned CNN compiler. This is an exact union-of-words
lookup, NOT a general continuous PWM compiler. Data generation and
C compilation excluded from inference. Neural training time
excludes common preconversion to onehot; explicit fit includes
sequence feature extraction and discovery. Not a matched
full-compute/peak-memory evaluation.

## Conclusions and limits

The important benchmark outcomes are recovery of true mechanisms,
noise fitting, and real executed cost, not marginal improvement
in aggregate expression R². The tested random CNN misses most
effects even after extended training and validation checkpoint
selection; the explicit pooling approach is materially better
in this pilot, although rare effects remain a severe problem.
This is one fresh seed of a simplified synthetic benchmark with
a particular CNN architecture/optimizer, not a universal claim.
Next: multiple seeds, matched strong CNN tuning and longer
seeded controls; restore true pair interactions and vary data
size/noise. Compare same-capacity learned continuous PWM banks
with and without recursive discovery/revision, and compiled
affinity evaluation. On actual expression data use independent
designed motif perturbations and context transfer, as true
mechanism labels are not generally known. Report uncertainty,
negative results and actual time/memory. Archive raw per-stratum
results, 192-epoch validation trace and timing blocks in
cnn_pwm_mechanism_pilot_42006.zip (conversation artifact,
SHA256 4011752722a9d2741b0568d5313e309b6af8a50b38e5661e6b2ca3772583480e).
