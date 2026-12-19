# R016 | A single contrast recovered the earlier loss but did not replicate

19 December 2026 · [Protocol](RESIDUAL_PROTOCOL.md) · [R015](SOFT_RESULTS.md) · [Sahu et al. data and credits](DATA_SOURCE.md)

**Keep the family means as the default.** One additional spacing contrast recovered 88% of the loss seen after pooling in R015. On 2,663 previously unused pairs, the means alone performed slightly better. Uncertainty includes both a useful contrast and a small penalty. The choice of residual depended on which folds were used.

## What was selected?

The three-coordinate fit uses the means of ABC and DE and the difference A − C. Letters refer to the five RMS-scaled spacing statistics retained in R015. Each column below is a fitted weight in the original five-feature basis.

| ID | Pair of matrix seeds | Gap (bp) | Pooled | Selected | Full |
|---|---|---:|---:|---:|---:|
| A · 610 | GGGCATGT × GGGCATGT | 2 | .1238 | .2123 | .2126 |
| B · 899 | GACATGT × GACATGT | 3 | .1238 | .1311 | .1293 |
| C · 658 | GGGCATGT × GACATGT | 2 | .1238 | .0499 | .0519 |
| D · 341 | TACGTCAT × TACGTCAT | 5 | .0913 | .0913 | .1255 |
| E · 389 | TACGTCAT × TTTACGAC | 5 | .0913 | .0913 | .0580 |

The selected model constrains B's weight to the average of A and C and gives D and E equal weights. This explains how one difference can reproduce the first three coefficients closely. The fitted differences alone cannot establish biological interactions.

## Matched prediction

Lower log loss is better. Each model predicts which member of a promoter–shuffle pair is the original. Every row includes the same nuisance variables and unspaced soft-pair statistics. Spacing dimensions count additional free coefficients only.

| Spacing representation | Dimensions | Previously unused pairs (2,663) | Earlier evaluation (11,455) |
|---|---:|---:|---:|
| None | 0 | 0.489571 | 0.511150 |
| Orthonormal means | 2 | **0.486349** | 0.508988 |
| Means and A − C | 3 | 0.486431 | 0.508529 |
| Separate variables | 5 | 0.486630 | **0.508471** |
| R015 means scaled to unit RMS | 2 | 0.486366 | 0.508964 |

**Primary comparison.** On unused pairs, pooling loss minus selected loss was −0.000082 (paired 95% CI −0.000739 to +0.000575). The selected fit ranked 2,021 pairs correctly versus 2,023 for pooling and 2,020 for the unrestricted model. Even the unrestricted model failed to improve on pooling here, so a recovery percentage has no useful interpretation on this panel.

**Retrospective comparison.** On the earlier evaluation, the selected fit recovered 0.000435 of the 0.000493 gap between R015 means and the full model (88.3%). With the orthonormal scaling used in R016 it recovered 88.8%. These point ratios have small denominators. The new interval includes the earlier estimated gain, so these samples do not resolve whether the gain differs between panels.

[Losses and counts](sahu_r016/prediction.tsv) · [Paired loss intervals](sahu_r016/comparisons.tsv)

## Evidence for activating a residual

- The [prespecified five-fold run](sahu_r016/selection.tsv) used only 15,000 discovery pairs for choosing the subspace. AC+DE minimized out-of-fold loss. Dropping DE cost 0.000054, within one paired standard error (0.000096). Pooling alone missed the cutoff. The one-SE rule favoured AC.
- Across [ten fixed fold assignments](sahu_r016/joint.tsv), seven chose pooling and three chose AC. The lowest-loss model before the simplicity rule included AC in nine runs. Fold changes reuse observations, so these are sensitivity checks.
- The AC score of 2.24 was the largest among four differences. The [pooled null simulation](sahu_r016/null.tsv) yielded a maximum-adjusted p of 0.086. This is conditional on the mined catalogue and assumed logistic model. Discovery data were used to mine and fit features. Treat this as a diagnostic.
- The unused panel comprises R011 rows labelled unused (permutation positions 22,000–24,999 inclusive), with 337 pilot overlaps removed. Exact sequence and reverse-complement overlaps were excluded. The observations come from the same study, and related reads may remain. No independent biological replication or expression measurement is implied. Normal intervals assume independent pairs and condition on fixed trained models.

## Reversible representation

For a five-vector of row features x, write Q for the active orthonormal columns and R for an orthonormal completion. The selected columns are the two family sums divided by √3 and √2 and the AC difference divided by √2. The active coordinates are xQ. Two dormant coordinates xR suffice to recover the original row exactly in real arithmetic.

$$
x = (xQ)Q^T + (xR)R^T, \qquad
\lVert Q\theta\rVert^2 = \lVert\theta\rVert^2.
$$

This identity preserves the ridge penalty when comparing subspaces. The original R015 averages used a different scaling, hence the separate comparison. The active predictor only reads three coordinates. Storing both parts still requires five numbers and forming them uses all five input statistics. This experiment tests predictive parameter reduction. It establishes no extraction speedup.

## Reproduce

Use Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this directory, set INPUT to the directory holding the [pinned autoseed files](DATA_SOURCE.md). The source verifies the input digests and old split manifest. The following commands use separate outputs and a new cache.

```bash
set -e
INPUT=/path/to/autoseed
python -m unittest test_selective_residuals test_soft_spacing
for phase in discover confirm evaluate; do
    python soft_spacing.py "$phase" "$INPUT" --cache scratch016 --out prior016
done
python joint_solver.py --cache scratch016 --out run016
python fast_lock.py --cache scratch016 --out run016
python selective_residuals.py evaluate --input "$INPUT" --cache scratch016 --out run016
python verify_residuals.py --cache scratch016 --out run016
```

[Selection and reversible encoding](selective_residuals.py) · [Batched constrained optimizer](joint_solver.py) · [Coefficient fitting](fast_lock.py) · [Locked model](sahu_r016/locked.json) · [Cross-check](verify_residuals.py)

The batched solver uses a full-model Hessian as a preconditioner and iterates until all restricted gradient components are below 1e−6. The reference path fits each subspace separately with L-BFGS. Small differences in convergence and threading are expected. The independent solver check uses the same feature representation and folds.

Seven unit tests passed. [Numerical checks](sahu_r016/checks.tsv) on both panels gave a maximum absolute reconstruction error of 6.22 × 10⁻¹⁵. The two solvers selected AC, with maximum absolute differences of 7.19 × 10⁻⁹ or less in cross-validation loss and 2.31 × 10⁻⁸ or less in evaluation loss.
