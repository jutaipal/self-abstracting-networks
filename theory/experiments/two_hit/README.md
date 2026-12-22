# Two-hit matrix abstraction (2026-12-22)

## Objective
Start with aggressive abstraction. A single counterexample creates a dormant hypothesis; independent recurrence supplies evidence for reversible structural revision. Separate permission to explore from permission to predict, following reasoning_helper and RECURSIVE_ICK.md. This is a design proposal, not a validated neural architecture.

## Matrix formulation
For a batch of candidate features X (n x d), outputs Y (n x m), and operating weights W (d x m), let R = Y - XW. A frozen graph can supply X and R instead. Compute evidence C = X^T R, exposure Q = (X elementwise squared)^T 1. For binary candidate features and a prespecified extreme-residual indicator H (n x m), hit counts N = X^T H. Retain signed counts separately. Each experimental origin contributes at most one hit per candidate/output/sign; aggregate within origin before summing. Record origin IDs or use disjoint discovery and confirmation batches. Counts alone do not prove independence.

Dormancy means evidence exists but the corresponding correction is not enabled. Use W = W_general + M elementwise Delta, where M is a binary activation mask. A dormant candidate has M=0; it need not occupy a dense trainable parameter slot. Newly proposed feature columns may be appended only upon activation. Fit corrections jointly with active features, using independent fitting data and conditional residualisation; validate on fresh data. Reversible surgery preserves the original graph until acceptance.

## Efficient storage
Use sparse keyed records for one-hit hypotheses, storing feature signature, output, residual sign, origin, context version and exposure or null-frequency estimate. Promote to a richer sufficient-statistic record after independent recurrence. The logical evidence matrix can be sparse COO/CSR or a hash table; do not materialise all candidate interactions. Batch sparse matrix products for active candidates. Compare against dense evidence and ordinary residual discovery at equal compute and memory. A sketch may nominate candidates but hash collisions must not count as verified recurrence.

## Forgetting
Optional E_t = lambda E_(t-1) + X_t^T R_t and Q_t = lambda Q_(t-1) + exposure_t for nonstationary estimation. Decayed statistics are not independent hit counts. Preserve distinct-origin evidence and use calibrated weighted variance if testing decayed estimates. Prefer no decay in stationary initial experiments; evict or archive unresolved candidates by explicit memory budget and record eviction. Do not erase verified rare features simply because they have not recurred recently. Context changes trigger revalidation, not permanent blacklisting.

## Statistical gate
For fixed candidate with null recurrence probability p, probability of at least one hit in B independent confirmation trials is 1-(1-p)^B. Correct for the discovery-selected candidate family; estimate p from independent background or use dependence-preserving randomisation. Two hits are not universal proof. Retain unresolved hypotheses; use independent conditional prediction improvement to verify edits. Heavy-tailed noise, correlated families, batch artefacts, common signatures and adaptive repeated looks are explicit adversarial controls.

## Next pilot
Compare frozen general rule, one-hit activation, two-hit activation, calibrated two-hit, and ordinary conditional residual fitting. Match candidate language, data and budget. Vary rarity, background frequency, dependence, and memory decay. Measure mechanism recall, specificity, feature retention, catastrophic errors, MSE, peak memory and computation. Test reproducibility across seeds and null permutations; preserve raw results. No numerical results claimed in this commit.
