# Noise-aware feature abstraction: motifscan generalisation

This is a fixed-dictionary pilot, not an end-to-end neural network or a new general search algorithm. It complements the existing Hasse and wake–sleep work.

The original motifscan idea is to test added specificity against conditional sampling variation. Here the analogue is the reduction in squared residual error after adding an orthogonalised feature. Candidate monomials of degree 1–3 are directly accessible even when their lower-order parents are uninformative. Discovery and confirmation use separate observations; confirmation is joint partial regression with HC3 standard errors. The first experiment compares single-split Holm selection, uncorrected discovery, hierarchical screening, polynomial Lasso and random forest.

The follow-up repeats 60/40 discovery/confirmation nine times, assigns p=1 to unscreened terms, applies Bonferroni within each split and uses the fixed 0.5 quantile divided by 0.5. This is a conservative multi-split procedure (cf. Meinshausen, Meier & Bühlmann, JASA 2009, P-values for high-dimensional regression). Final coefficients are refitted on all development observations; final test data never enter selection.

## Run

From the repository root:

    OPENBLAS_NUM_THREADS=1 python experiments/feature_benchmark.py
    OPENBLAS_NUM_THREADS=1 python experiments/multisplit_features.py --reps 30 --output results/multisplit_features.tsv

The first script writes CSVs next to itself. The second writes individual runs and prints means. The committed summary is rounded to three decimals.

## Follow-up results

30 repetitions; 400 development and 1000 independent test observations per synthetic run; 12 independent binary predictors, 298 candidate terms. For real data, 75/25 splits of the sklearn diabetes and breast cancer datasets (first ten measurements only); R² for diabetes and AUC for cancer, using least squares even for the binary target. The real splits overlap, and should not be treated as independent studies.

- Mixed and pure triple: multisplit recovered all planted terms in every run with no false terms. R² .762 and .620.
- Null: uncorrected found false terms in 27/30 runs, single Holm in 1/30, multisplit in 0/30.
- Weak: multisplit recovered 2.4/3 true terms on average, single Holm 2.6/3. Multisplit lost sensitivity, though both improved on the uncorrected test R².
- Cancer10: single Holm .980 AUC with 3.63 terms, multisplit .978 with 2.13 terms.
- Diabetes: single Holm .429 R² with 2.07 terms, multisplit .438 with 2.00 terms.

See ../results/multisplit_features_summary.tsv. No claim of superiority on real datasets or formal finite-sample error control: HC3 tests are approximate, candidate screening can omit true terms, and correlated predictors can proxy for omitted signal. Zero false discoveries in 30 trials is not proof of a 5% family-wise bound. The real benchmark is not an independent replication of the earlier dataset choice. Full enumeration, known polynomial primitives and independent synthetic features favour these methods; term count is not full description length.

## Next experiments

1. Bidirectional abstraction: compare joint deletion/replacement of groups of terms with coordinated particularisation, on correlated predictors and rare context-dependent residuals. Use an untouched outer test.
2. Avoid full enumeration: generate low-dimensional candidate subspaces from residual covariance or tensor sketches, allow random jump controls, maintain memory of rejected equivalent representations.
3. Test power and false discovery under correlated/nonlinear data, replicate noise, omitted variables and different sample sizes. Consider calibrated permutation, selective inference or independently validated model-level loss contrasts rather than treating coefficient tests as universal equivalence tests.
4. Feed the confirmed residual features into the existing shared-head wake–sleep experiments; compare against equally expressive fixed and regularised networks, and track prediction vs structural description length.
