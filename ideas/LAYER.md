# First test on a noisy layer

**Decision.** The raw cube is too destructive for overlapping rules. Keep the idea of comparing rows, and test whether pooling only on the input side fixes the failure.

Each entry is the mean over 20 seeds. The first number is clean per-entry squared error, the second is recovery of individual rare effects in percent. Lower error and higher recovery are better.

| Estimator | Separate blocks | Shared outputs | Scrambled signs |
|---|---:|---:|---:|
| Training mean | .05494 / 78 | .05494 / 79 | .05494 / 78 |
| Entry threshold | .01696 / 39 | .01706 / 38 | .01698 / 38 |
| Ordinary SVD | .02129 / 65 | .02101 / 60 | .06644 / 71 |
| Gated normalised cube alone | .01708 / 34 | .03338 / 11 | .17631 / 7 |
| Same cube with exceptions | .00624 / 35 | .02134 / 15 | .01571 / 24 |
| Gated ordinary SVD with exceptions | .00602 / 52 | .00652 / 50 | .01836 / 39 |
| Gated normalised SVD with exceptions | .00486 / 64 | .00674 / 48 | .01617 / 49 |

For **separate blocks**, normalisation reduced error versus matched gated SVD by 19.2% (20/20 seeds, paired difference −.001157, SE .000112). It retained 7.95 hidden units and 46.6 exception weights on average, about 2,082 real weights versus 16,384 dense, excluding indices. Exception MSE worsened from .0932 to .1244. For **shared outputs** the risk difference was +.000218 (SE .000152), with no clear benefit. The cube alone is generally full rank. Keeping a residual is essential when private effects matter. A high recall by itself is cheap here. The unregularised map also has 4.2% of null entries above magnitude .5.

## Protocol

- A 128 by 128 linear layer maps one-hot inputs to noisy multivariate outputs. Randomly permuted signed rank-one blocks have sides 40, 28, 20, 14, 10, 7, 5, 4. Individual factors have independent magnitudes uniform on [.85, 1.15]. Last three groups get four training observations per input, remaining groups get 16. Independent output noise has SD .8. Simulate exact Gaussian sufficient statistics for training and equally large independent validation. Add 24 private effects inside blocks and 24 outside, each ±2.2. The learner sees the estimates and standard errors only.
- Shared outputs sample each group's columns independently. Scrambled signs preserve locations and absolute shared magnitudes and destroy the imposed sign coherence. These are still sparse blocks. Group size and sampling frequency are deliberately confounded in this first test.
- Select by mean validation squared error across all entries. Gate training weights at 0, 1.5, 2, 2.5, 3, 3.5 or 4 standard errors. For the cubic pass use the [degree formula](THEORY.md). In a separate comparison take singular vectors of the gated ordinary or normalised matrix, undo scaling, orthogonalise each side and project the **unmasked training estimate** onto both subspaces. The two versions search the same ranks (1–10, 12, 16, 24, 32, 48, 64). The core can be absorbed into one factor. Ordinary SVD uses the same rank grid without gating or exceptions.
- The optional exception path returns to the individual training estimate where its discrepancy from the proposed shared map exceeds 2.5, 3, 4, 5 or infinite standard errors. These are tuning parameters, not significance tests. Compactness counts factor and residual values, excluding addresses and training state.
- Test risk is the exact mean squared error against the hidden clean map for uniformly sampled input and output. Rare recovery counts non-private active entries in low-count rows whose estimated / true effect is in [.5, 1.5]. It measures intervention effects, not recovery of an entire latent group. Private MSE scores the full prediction where a private effect was added. Null false positives use magnitude >.5.

Run `OPENBLAS_NUM_THREADS=1 python layer.py` here with NumPy 2.3.5. [Code](layer.py) · [All seeds and ablations](layer.tsv). Seeds 8201–8220. The separate sign-scrambled control has structured magnitudes, so it tests the role of sign agreement only.
