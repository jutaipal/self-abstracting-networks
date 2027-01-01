# Locked experiment 1 · Does admission limit power?

Commit this specification and solver before generating confirmatory panels. The 32 exploratory panels in DIAGNOSIS and the 16 software checks in results/dev are excluded. The latter replayed bit-for-bit on a second run. No tuning on confirmation or test results. Archive corrections as new rounds.

## Endpoints

Primary comparison on 128 independent random-sign panels, scale 0.35, eight tasks, per task 600 discovery, 300 confirmation and 600 test examples. Compare **ranked** against the untouched RSGL v0.5 variance-component solver on (1) selection of exactly both correct columns with zero extras per panel, and (2) mean task R² against noisy test labels, paired by panel. Report 95% paired bootstrap intervals with 10,000 draws (seed 7113) across panels. Reject a hard information-floor interpretation if both lower limits exceed zero and the two complete-null false activation rates are compatible with 5% or smaller by two-sided exact binomial intervals. This criterion is a decision aid. It neither certifies a universal winner nor proves exact 5% calibration.

Secondary analyses include nested prefixes of 150/75 and 300/150, independent random-sign 0.20 and 0.60, shared-sign 0.35, 256 matched permutations and 256 original R5 nulls. Use full row permutations independently within each task and partition. Shared-prefix results must stay paired. Independent seed spans, generators and sample counts are in vc_trial.py. Each task uses fresh samples and distinct column and noise generators. No data source, fitted coefficient or test row crosses training/confirmation/test. Known task identities and identical feature semantics across tasks are given. This is not unseen-task transfer.

## Comparisons

All proposals use the v0.5 train-only ranking and its up-to-ten shortlist. Each frozen update uses centred training inputs, independent one-feature slopes by task and a shared empirical second-moment shrinkage towards zero. The constant is the train mean per task. The ranked rule assigns error budget proportional to 1/rank² with total .05. The uniform ablation uses equal weights. Both use the actual Gram matrix of changes. Remaining controls follow.

- Exact native parent R² and support via the original function. Only the data loader is substituted with the same cached splits. Also evaluate its selected support with the common slope estimator to isolate the choice of features.
- Eager deployment of the first two, without a check. Train-only Fisher combination across independent task correlation tests with a full-library Bonferroni correction is a deliberately simple control that skips confirmation. Neither arm is approved for release.
- Fresh confirmation with a sign-blind Fisher combination or a signed, task-centred projection against the fitted direction, both with Bonferroni over the shortlist. Include full and half amplitudes for the signed rule.
- Rollback to the frozen mean. The two plant IDs and exact coefficients are evaluator-only. Every discovery panel uses the original v0.5 library with a supplied product.

## Metrics and resources

Archive selected entries with gates, count of planted columns in the top two, retention, false positives and any false activation by panel. Signed recovery requires the correct sign and at least a quarter of the true amplitude for each of 16 planted task coefficients. Record error against the noiseless conditional mean and the fraction of panels harmed versus rollback, with a 1e-14 tolerance. A catastrophic scalar error exceeds 0.35 in absolute clean units (roughly 3.6 weak coefficients at the primary scale). Report its rate and conditional mean severity. Null controls have no feature truth. On permutations, clean zero is a reference to the population intercept.

The conditional bound concerns expected squared loss on a fixed confirmation design with independent homoskedastic Gaussian errors. It does not assert causal discovery, support FWER under alternatives, a guarantee on unseen rows, or a minimum code for transmitting a model. A positive coefficient alone can be arbitrarily small. Check signed effect size and prediction as well as support.

Single-threaded BLAS per worker, two CPU workers by default. Record data time, common proposals plus all ablations time, native baseline time, and per-worker high-water RSS separately. Repeatable metrics and platform-dependent times have separate files.
