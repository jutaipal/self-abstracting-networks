# 24-epoch pilot and prespecified longer CNN control

Protocol c6f10f5, source dd8caeb, executed file blob
afe0f7f8d656487d0af8e369ae871aaa2bc56eed verified. Reproduce from
this directory: PYTHONPATH=../revisable_pooling python cnn_pwm_pilot.py
42006. Same MR004 generator with all pair coefficients zeroed. One
dataset and initialization; 113 active motif-context strata (84
active motifs; some active in both contexts). Recovery means average
signed matched-insertion effect within 50–150% of truth, not a count
of distinct TFs or identified internal filters. True insertion effect
includes any changes to other motifs. CPU PyTorch 2.10, two threads;
single timing environment, no memory profiling. Ridge fit time
includes discovery and raw feature extraction, except oracle has
true filters. Neural training uses preconverted input tensors,
includes validation, and seeded CNN adds exact-bank discovery time.
Pooled-head parameter count excludes dictionary storage; frozen
affinity and oracle counts include stored matrices.

| Method | Active strata recovered /113 | Rarest quartile /28 | Test excess MSE | Train excess MSE | Train noise tracking | Null insertion MSE | Fit seconds | Median batch256 inference ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random CNN (24 epochs) |2|0|3.778885|3.551491|.170320|1.144698|9.039|4.545|
| Seeded CNN (24 epochs) |23|0|2.188084|1.813631|.274461|.769274|9.679|2.743|
| Frozen seed affinity |23|0|2.358846|2.089369|.126257|.799253|.935|7.742|
| Supported pooling |44|1|1.236529|.942488|.342374|.380982|1.445|8.572|
| Oracle PWM |105|24|.159400|.124463|.121223|.281676|.129|8.017|

Rarest-quartile intervention skill random .0582, seeded .1334,
frozen .1416, pooled .2345, oracle .9079. Random best epoch23;
seeded best24. Pooled has 67.3% lower test excess MSE than random
and approximately 6.26x shorter fit time, but slower measured
inference; no execution advantage established. Noise tracking is
mean (prediction - true signal)*(label - true signal) on a split.
Higher positive train value is consistent with learning noise;
pooled's train tracking is greater than random CNN here, not
evidence of superior noise rejection. CNN is largely underfitting
at this budget, not evidence of inevitable overfitting. Null
insertion errors include collateral true effects and are not
direct counts of false binding motifs. Both learned approaches
miss many rare effects.

## Longer control (declared before execution)

Extend exactly the random CNN and same dataset/initialization to
192 epochs, keeping optimizer, batch order and validation
checkpoint selection unchanged. Record best validation checkpoint
through 24/48/96/192, no target-informed selection. Report train
and test excess/noisy risk, noise tracking, strata recovery,
rare skill, null errors and fit times at each prefix. Training
budget is intentionally larger than the original 24 epochs.
It tests whether the early deficit closes with compute and whether
the model starts fitting sampling noise. This is a follow-up
motivated by observed incomplete convergence, not an independent
seed or a systematic CNN hyperparameter search. A negative
or improving CNN result is equally informative. Do not change
architecture, test thresholds or data after viewing. No conclusion
about all CNNs, training optimality or full MR004 pair interactions.
