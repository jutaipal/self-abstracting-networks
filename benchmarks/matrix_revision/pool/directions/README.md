# Learning directions from predictive residuals

This extends the pooling question to single-output problems with unknown latent directions. The previous context gate is not used. The original coordinates are observed but the relevant projections are hidden.

## Derivation

Let x be standard Gaussian and y = xᵀ B x − tr(B) + independent centered noise, for symmetric B. The Gaussian fourth moment gives E[y xxᵀ] = 2B (the trace term cancels). Hence predictive directions are recoverable even with zero linear correlation. Distinct eigenvalues identify axes up to sign. With repeated eigenvalues only the associated subspace is identifiable. This identity is not assumed exact for correlated sequence counts.

Given residual r from the current prediction and training design X, compute

    K = Xᵀ ((r − mean(r)) ⊙ X) / n
    F = I − K K / (||K||²_F + ε)
    S = K (I − F^16)

Use four squarings. Each eigenvalue t receives relative gain 1 − (1 − t²/(||K||²_F + ε))^16, bounded between zero and one. Near zero the response is cubic, while large components approach a linear response. For each row form s = xᵀ S x and center using the training mean. Add s times (sᵀr)/(sᵀs + ε) to the fit and recompute K, four times. Each training step cannot increase training squared error by the scalar least-squares identity. This gives no guarantee for test error. Recomputing K allows directions to rotate. The method neither counts features nor explicitly merges or splits discrete units.

The residual block uses smooth matrix operations without eigendecomposition or dense inversion. Validation fits a scalar amplitude to the accumulated correction. The conventional initial linear ridge uses a dense solve and discrete validation grid, so the entire experimental pipeline is not differentiable. Quadratic ridge uses conjugate gradients on centered quadratic features and the same linear baseline. The chosen penalty grid and cost of six fits matter for timing. Timings in ms exclude data generation. Validation is reused for baseline selection and calibration, so only test scores measure generalization.

## Synthetic findings

64 independent Gaussian coordinates, four random orthogonal hidden directions with signed effects 0.65, −0.47, 0.28 and −0.19, unit noise. The known amplitude-120 nuisance was subtracted exactly. This does not test discovery of the dominant mechanism under masking. Each run uses 400 additional validation rows and 1200 independent test rows. Test MSE targets the noiseless response. Seeds 1–3 preceded the revised design. Fresh results use 24001–24016.

At n=2300, revised MSE 0.473 vs 0.826 quadratic ridge (paired mean difference −0.354 ± 0.018, descriptive 95% t interval half-width). Versus validation-calibrated cubic the difference was −0.006 ± 0.050, inconclusive. Off-mechanism power 0.321 vs 0.431 ridge and 0.223 calibrated cubic. At n=768 revised MSE 0.970 lost to calibrated cubic 0.930. The original uncalibrated cubic gave negative test R² on permutations.

In fresh.tsv recovered counts effects whose squared error along the given true direction is below half its squared amplitude. False measures twice the squared Frobenius norm outside the span of the four true rank-one projectors, equal to the corresponding centered Gaussian prediction variance. This includes angular errors. On permutations inspect total instead. A separate post hoc check in angles.tsv matches the four largest absolute fitted eigenvalues to hidden axes by maximizing total squared cosine. Count signed matches above 0.5 squared cosine with the right eigenvalue sign. At n=2300 revise matched 4/4 on all seeds vs 3.56 for cube and zero for permuted revise. Mean squared cosine for the two weaker directions was 0.774. At n=768 revise matched 2.31. Scoring alone uses eigenvectors and assignment. Repeating seed 24001 reproduced metrics exactly, and an orthogonal rotation preserved the tested non-diagonal methods within 1e−9 (audit excludes quadratic ridge).

## Measured expression

Reuse the [repository yeast pilot](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/real_expression/yeast_random_pilot) based on [Vaishnav et al.](https://doi.org/10.1038/s41586-022-04506-6). The pinned external data remain upstream. Same 3330 trimmed inserts and original LCG shuffles 27101–3. Combine D+C for 2300 training rows, V=400 and T=630. Only standardized insert length and oriented triplet counts are supplied. No test insert shared an exact 18-mer in either orientation with training or validation. This limited audit cannot exclude shorter similarity or shared experimental effects.

Mean test MSE 6.146 vs linear 6.556 and quadratic ridge 6.274. All three splits favored revision over both. Mean test R² 0.635 vs 0.611 and 0.628. Cubic alone reached 0.632. The original repository exact 6-mer bank reported 0.618 on these splits. A separate later affinity experiment reported 0.646 on different splits, so no overall record is claimed. The test sets overlap and come from one library. No biological direction labels exist here. The training-only shuffles in yeast.tsv keep validation intact. Joint training and validation permutations in null.tsv (20 per split) gave mean test R² −0.011, maximum 0.036.

## Reproduction

From this directory with NumPy, pandas and SciPy, use the following. Pilot files correspond to commit 1ef65ac. Test results are per seed and method. The raw input is verified against its Git blob before fitting.

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec '
    curl -fLsS https://raw.githubusercontent.com/1edv/evolution/bf4a41983a82ac81b3ef60fa33fc0e253760c73d/app/Random_testdata_complex_media.txt -o yeast.txt
    python directions.py fresh
    python directions.py yeast yeast.txt
    python audit.py
    python null.py yeast.txt
    ' > reproduce.log 2>&1 &
