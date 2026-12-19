# DREAM second-stage prediction, 19 December 2026

Parent 3f27dffe. Freeze before evaluating the new 100000 rows. Fixed
first-stage predictors use the original 300000 training and 20000
validation allocation. Sample another 300000 train and 25000 tune
from both train shards with seed 8432 via split.py. Test on the next
100000 eligible validation-shard rows after the prior 50000, in the
original seed 9067 ordering. Exclude exact and reverse complements
across all these splits including all earlier 461103 rows. One assay.
No claim of disjointness from data used elsewhere in the repository.

The primary candidate adds the rank-nine spatial correction and
the second spectral fit ("refresh") to the frozen score. Compare its
paired MSE with the additive correction plus the identical refresh.
This isolates the value of adding compressed interactions to an
already recalibrated model with individual feature responses.
Also compare to the previous frozen model, refresh only, calibration,
uncompressed spatial, full motif pairs and random projection.
Use row-wise paired normal 95% intervals conditional on training.
Other comparisons are exploratory. Track the same rank without refresh.
Training choices are recorded in tuning.tsv, rank.tsv, gate.tsv and
refresh.txt. The rank is the minimum validation loss over 0 to 60.

A secondary subset has at least one capped exponential PWM peak of
100 or above in a channel where this event occurred in (0,1%] of
the second training sample. Threshold chosen from training frequencies.
This tests performance on rare inputs only. Use all remaining inputs
as the complement. Report Pearson squared and both retrospective DREAM
weighted scores with per-subset results. The archived challenge data
have been evaluated before. No submission or further tuning on these
sets. Frozen parameter hashes identify this run across possible
numerical variations of a refit.
