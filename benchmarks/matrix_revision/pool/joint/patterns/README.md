# Blocks, diagonals and disappearing edges

![Matrices with common inputs and 60% shared noise, plus a matched joint permutation](transfer.svg)

Rows are source predictors and columns are target tasks. F1–F3 are groups of four. The hidden family order is used only for reporting, so this figure does not demonstrate unsupervised clustering. Each column of panels uses a different colour scale. Values are means over seeds. Small negative held-out gains can result from estimating an unnecessary coefficient.

## Reading the graph

1. For binary features, XᵀX counts common occurrences. Divide each row by its diagonal entry to see how often the column is present given the row. A particular points strongly to its general. The reverse edge can be much weaker. Ordinary correlation loses this direction.
2. For directed predictive edges, measure held-out MSE reduction when adding the column to a model already using the row. Repeat with a proposed general included in both models. An edge that disappears may reflect common coverage. A surviving edge suggests additional information given that model. A growing edge can reveal a contrast that marginal analysis missed.
3. For learned predictors, compare how each transfers to other contexts. A common solution should predict broadly within the relevant group. Particular corrections can improve just their own task. These patterns are empirical tests, not identities or causal labels.

## Binary cases

patterns.py uses 4096 training and 4096 fresh test rows per seed, 32 seeds. G has probability .4 and P1–P4 partition it uniformly. U and V are balanced binary features with 20% disagreement, independent of the family. Standard Gaussian noise is added. Observed sibling correlations are −.110 before and −.332 after removing G. Independently sampled overlapping children of G with the same marginal frequencies give +.172 and +.006 respectively, even though parent-child correlation is .409 in both constructions. Negative sibling correlation can be a consequence of a partition alone.

Fit separate means for binary joint states by matrix products. Under 2G + U + V, P2 adds .1994 after P1 and P1 adds .2018 after P2. Both drop to approximately zero once G is included. U and V retain .1584 and .1566 in the corresponding comparisons despite correlation .597. Add 1.2(P1 − P2) to the target, keeping X identical, and the P2 gain after P1 rises from .0079 without G to .0959 with G. Thus removing the general can expose an effect as well as erase one. Pure XOR also gives two positive incremental gains, so two-way gain alone does not establish two independent mechanisms. See patterns.tsv and edges.tsv. Omitted diagonal entries are not used. Zero-variance residual correlations are undefined and represented by zero in the code.

## Transfer on learned matrices

Use the preceding conditional.discover learner unchanged. The general and private candidates are its final shared estimate and its final local residual estimate. Local is the original local revision. No group assignments are given to the estimator. Refit on 16 fresh seeds, then use independent synthetic probe inputs, common across tasks. Probe response is the true quadratic task plus fresh unit noise, omitting the independent nuisance to isolate transfer. This is a diagnostic with additional examples, not the old end-to-end MSE benchmark. Probe coefficients and intercepts are estimated on 192 examples, scored on 512. For each source, residualize its prediction and the target response against the target's general on calibration rows. Fit the one residual slope by dot products, apply that same projection and slope on test. Each cell is the reduction in target MSE. Compare means within seed before taking paired t intervals.

On independent training inputs, general gain was 1.062 self, 1.064 peer, −.011 outside. Private gain given general was .0816 self, .0008 peer, −.0082 outside. The self-minus-peer private contrast was .0808 ± .0109 (descriptive 95% interval half-width). For aligned inputs with 60% common noise, general gain .942 self vs .936 peer, private .0780 vs −.0009. That private contrast was .0789 ± .0083. Joint permutation preserved peer activation correlation .760 but peer general gain was −.0069 and the private contrast .00009 ± .00115. Without families the general gave .017 self and the private added .800. This is a distinction between common activation and transferable value. Peers can borrow training information from the target via attention. Probe rows are independent of training but this is not transfer to a task excluded from training.

## Measured yeast expression

Same [source](https://github.com/1edv/evolution/blob/bf4a41983a82ac81b3ef60fa33fc0e253760c73d/app/Random_testdata_complex_media.txt) and split convention as [directions](../../directions/README.md), Vaishnav et al. (2022). Exact presence implications on 3330 inserts recover 508 distinct four-letter to three-letter prefix or suffix links without inspecting word identities in scoring. The reverse occurrence fraction averages .373. Pearson top two per four-letter word recovered 500 of the 508 among 512 proposed links. This is syntax, not evidence of biological function. The descriptive graph uses all unlabeled rows and is not used to choose predictive features.

Predict expression from length and oriented triplet counts. Take counts of four-letter words grouped by prefix, subtract each row's four-extension mean per prefix, standardize and remove the training projection on the general count matrix. Fit ridge to the expression residual. The full triplet model includes terminal positions, while the extensions count only positions with a following letter. Penalties use validation MSE, including a no-update option. No test insert shares an exact 18-mer in either orientation with the fitting or validation sets. This does not rule out shorter similarities or shared experimental effects.

Mean test R² .611 general, .623 four-letter counts alone, .633 with unadjusted contrasts, .634 with residualized contrasts. MSE 6.556 to 6.161. Matched shuffled contrast rows gave .610. Shuffling the training and validation labels together 32 times per split gave mean −.009 for the residual model. The three splits overlap. The improvement is chiefly from adding finer information, with little evidence of a special advantage of orthogonalization. Individual causal effects were not tested.

## Reproduce

From this directory, with NumPy, pandas and SciPy installed, supply the pinned file as yeast.txt. The script verifies its Git blob identifier.

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec 'python patterns.py && python yeast.py yeast.txt && python transfer.py && python figure.py && python checks.py' > patterns.log 2>&1 &

The matrix values are in matrices.tsv in the same order as the figure. transfer.tsv has per-seed summaries. yeast.tsv includes shuffles, with zero denoting the original labels. A direct matrix versus least squares comparison, binary cell check and seed replay are in checks.py.
