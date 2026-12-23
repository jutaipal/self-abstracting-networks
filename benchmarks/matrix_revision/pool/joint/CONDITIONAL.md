# What should be allowed to predict?

See [previous architecture](MODES.md) and [design and amendments](CONDITIONAL_PROTOCOL.md). This experiment distinguishes discovering a useful candidate from weighting candidates that already exist. It uses only synthetic data and does not establish biological mechanism recovery.

## Matched setting

Each of 12 tasks has 32 Gaussian inputs, four hidden orthogonal axes, 384 training, 192 calibration and 512 independent test observations. Small uses 192 training. Fit the supplied three-term tangent basis for the amplitude-120 nuisance on training rows. Mixed tasks have strengths (.65, −.42, .22, .30) with the last two effects present or absent in a balanced factorial pattern within each four-task family. The .22 axis is shared where active and .30 is task-specific. Only the evaluator sees the family labels and axes. No test rows enter discovery or calibration. Aligned tasks use common inputs and 60% common noise. The permutation control preserves those dependencies by applying a single row permutation across all contexts to the non-nuisance training and calibration targets, scoring against the nuisance alone.

Clean MSE includes nuisance approximation error. Off-mechanism power is twice squared Frobenius distance to the span of **active** projectors. This includes angular error and any response on inactive axes. Absent weak/private columns report mean squared amplitude on that specific absent direction, without the factor two. Weak and private intervention scores condition on presence and require squared error below half the true squared amplitude. Axis recovery separately requires correct sign and squared cosine above 0.5 under one-to-one matching of the four leading absolute eigenmodes. Axes count is out of three on average in mixed. Permutations have no active mechanisms. Intervals use paired differences over 16 seeds, never task rows, and are descriptive without multiplicity adjustment. Tables store per-seed means. Times in milliseconds cover discovery plus readout for all tasks, excluding common nuisance preprocessing and evaluation. Shared computations are timed once and charged to every applicable method. CPU timings are approximate.

## Algebra

Normalize each calibration prediction column of X to unit length with a small positive floor. A subset S is represented by a fixed binary mask over columns. For y given X and b use the working model of Gaussian noise of variance σ², independent centered Gaussian coefficients with variance 20σ² on included columns, and a common scale prior proportional to 1/σ² on the variance. The predictor averages over all subsets with equal prior mass. There is no discrete selection in the fitted map.

    A = I + 20 X_Sᵀ X_S
    b_S = 20 A⁻¹ X_Sᵀ y
    R_S = yᵀy − yᵀ X_S b_S
    log weight = −(log det A + n log R_S)/2 + constant

These follow by integrating the coefficients, using the determinant lemma and Woodbury identity, then integrating the common scale. The likelihood is a working assumption. Residual error from omitted quadratic directions need not be Gaussian. All subsets are processed together by batched rank-one elimination with positive pivots. The same fitted coefficients can be computed with observation-space covariance I + 20 X_S X_Sᵀ, independently verified including duplicate columns. Delete restricts the mixture to the full model and single deletions. Average enumerates 32 or 64 models, so it is a small-bank diagnostic with exponential scaling. Ridge and energy use the previous Newton–Schulz readout. Energy gates the entire model. Its threshold depends on the number of proposals. It is not a guarantee of false discovery control.

Five uses the previous shared and private snapshots at steps 4 and 16 plus the original local fit. Six adds the final unpooled 16-step local fit with exponent 32 instead of 8. This candidate has no context dependence and can retain weaker spectral components.

## Fresh tests

1. Seeds 29001–29016. On the same five proposals averaging vs energy decreased mixed MSE 0.2501 → 0.2475 (paired difference −0.00261, 95% interval −0.00370 to −0.00152). False power fell 0.1416 → 0.1324 but weak recovery fell 49.0% → 43.8% and private recovery 67.7% → 62.5%. Permutation power increased 0.0080 → 0.0187. Do not attribute the larger gains of six proposals to gating.
2. With energy unchanged on unrelated tasks, five → six reduced MSE 0.629 → 0.524, weak recovery rose 18.2% → 35.4%, private recovery 36.5% → 75.0%, and signed private axis recovery 46.4% → 65.6%. Mixed MSE fell 0.250 → 0.240, with cost about 61 → 88 ms. This is only partial recovery. The 32 exponent and 16 steps are design choices, not estimated effective sample sizes.
3. Seeds 30001–30016. Add H², H³ and H⁴ for H the sum of the final shared and private matrices. For an eigenvalue t this permits a learned polynomial response. Distinct eigenvalues can receive different gains, but equal ones cannot be separated by powers. Compare a coordinate permutation of these powers and conditional averaging over only their eight subsets. The original six are always included, and all variants retain a final energy gate. Mixed MSE difference poly minus six +0.00121 (−0.00199 to +0.00442), no clear advantage. Conditional minus six +0.00021 (−0.00237 to +0.00278). Unrelated MSE again fell 0.636 → 0.527 for five → six alone. Differences in full-null power across bank sizes are confounded by the changing energy threshold.
4. Seeds 31001–31016. Smooth the final shared fit with exponent four, regress its response out of training labels and search again with eight recurrent steps. Compare with the original target, local residual training, and projecting the new proposal on both sides by the complementary smoother. The seventh proposal raised mixed intervention retention from 52.1% to 55.2% (paired difference +3.1 percentage points, interval −2.7 to +8.9), but signed weak axis matches fell 52.1% → 45.8%, MSE rose 0.2368 → 0.2392 and false power rose 0.1351 → 0.1384. This rejects the interpretation that the nominal amplitude gain establishes better discovery. In unrelated tasks just 15.6% of weak axes matched for six, despite 43.2% amplitude retention.

Retain the six-proposal energy baseline. The stronger local candidate reproducibly helps across unrelated tasks. No general benefit of more complicated conditional scoring was established. The small sample and correlated-design controls caution against a universal mechanism claim. In particular, at 192 training rows in the second panel only 6.8% of private axes matched with six. A next study should isolate the effects of filter strength and extra computation at matched cost. Results are synthetic and do not imply biological mechanism recovery.

## Reproduction

In this directory with NumPy, SciPy and pandas, run the following. Pilot at b2f962c. Output files contain paired seed-level raw summaries, method means and contrasts. The check scripts verify observation-space calculations with exact duplicates, first-seed replay and the original energy implementation.

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec 'python conditional.py fresh && python conditional_check.py && python polynomial.py && python poly_check.py && python rediscover.py' > conditional_run.log 2>&1 &
