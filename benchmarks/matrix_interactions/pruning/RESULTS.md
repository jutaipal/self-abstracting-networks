# Statistical pruning results (18 Dec 2026)

Protocol/source committed at bbcfc52 before the full run. 20 seeds × 2 conditions × 7 methods = 280 runs; 12 seeds (91009–91020) fresh, eight previously used. All rows finite. Original conditional risk reproduced the eight archived Mac datasets with max absolute difference 1.6e-8. Unit tests for duplicate and zero columns passed. Native Linux CPU/NumPy 2.3.5/SciPy 1.17.0, single OpenBLAS thread; timings not comparable to Mac MPS timings.

## All 20 seeds per condition
Means per dataset (main recovery out of 40, pair recovery out of 3). Null counts are **all selected nontruth terms**, not just the three designated null interactions.

| Condition | Method | Excess MSE | Main recovered | Pairs recovered | Null main | Null pairs | Coefficients |
|---|---|---:|---:|---:|---:|---:|---:|
| enriched | original conditional | .0871 | 40 | 3 | 32 | 2.20 | 78.20 |
| enriched | BIC min support 8 | .0363 | 40 | 3 | .40 | 1.15 | 45.55 |
| enriched | BIC min support 3 | .0425 | 40 | 3 | .45 | 2.90 | 47.35 |
| enriched | Holm min support 8 | .0646 | 39.50 | 3 | 0 | 0 | 43.50 |
| natural | original conditional | .1258 | 40 | 1.55 | 32 | 3.40 | 77.95 |
| natural | BIC min support 8 | .0700 | 40 | 1.70 | 1.10 | 1.90 | 45.70 |
| natural | BIC min support 3 | .0573 | 40 | 2.15 | 1.10 | 3.15 | 47.40 |
| natural | Holm min support 3 | .1024 | 39.40 | 1.35 | .05 | 0 | 41.80 |

BIC at either support threshold improves risk in 20/20 enriched and 20/20 natural datasets, with all 40 main effects recovered in each. Enriched BIC s8 reduces excess risk ~58%, coefficient count ~42%, main false selections from 640 to 8 and pair false selections from 44 to 23; all 60 true interactions recovered. Natural BIC s3 reduces risk ~54%, coefficient count ~39%, finds medium interaction in all 20/20 seeds vs 11/20 original, and rare interaction in 3/20 vs 0/20. Three rare recoveries had 3–4 joint training observations. No recovery in absent-support cases. Low support also retains more false interaction terms than s8 (natural 63 vs 38 total); this is a precision/recall trade-off. Pair count is functional signed recovery within [0.5,1.5] × true amplitude; selected true terms and recovered terms are separately reported.

Independent Holm confirmation removes all sampled false pair terms in both conditions and loses some real main effects and weak interactions: natural medium recovery 7/20 at support 3 vs 20/20 BIC s3. It confirms 60/60 enriched pairs but 790/800 main effects at support 8. This illustrates hard-confirmation loss of weak signal with only 1500 confirmation observations; p-values are conditional on the selected model (possible omitted variable bias) and not a formal global false-discovery guarantee.

Fresh (12-seed) results support the same direction: enriched original/BIC8/Holm8 risk .0866/.0373/.0664; natural original/BIC3/Holm3 .1317/.0593/.0931. These are fresh seeds of the same generator, not a new task family. No superiority claim beyond sparse synthetic models.

Computation: mean fit FLOPs (approximate counted operations) enriched original 3.97e8 vs BIC8 3.00e9 vs Holm8 3.76e8. Natural similar. BIC implementation recomputes sufficient statistics after each deletion, so added cost is mostly avoidable by caching Gram matrix and rank-one downdates. No hardware counters. Mean wall time enriched original .264 s, BIC8 .497 s, Holm8 .230 s on this environment.

Conclusion: pruning improves prediction AND lowers representation complexity. Hard independent confirmation is useful for high-precision mechanism reporting, but BIC is better for predictive preservation of rare genuine effects in this experiment. Avoid treating BIC-selected terms as validated discoveries. Next: cache sufficient statistics for efficient deletion; combine low-dimensional evidence-guided predictive pruning with a separate confidence label, then evaluate cases with unknown shared representations.
