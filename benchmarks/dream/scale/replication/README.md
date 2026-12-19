# How much of a weak interaction should survive?

19 December 2026. The [protocol](PROTOCOL.md) and parameters were committed
at d7554df2 before evaluation. Commit 87166155 fixed a Python import name
collision before scoring. [Theory](THEORY.md) · [Scores](scores.tsv) ·
[Paired changes](comparisons.tsv) · [Learning curves](curves.tsv).

## Result on 250,000 additional promoters

The previous [rank-nine model](../field/README.md) discarded 51 directions.
Its earlier test set suggested a multiplier of 0.281 for their sum.
Using five independent calibration groups, we estimated **0.242**.
All five estimates were positive, ranging from 0.178 to 0.315
([folds](folds.tsv)). The multiplier and models were frozen before
evaluating this new set.

| Correction to previous rank nine | Fresh MSE | Pearson squared | Archived DREAM Pearson score | Archived DREAM Spearman score |
|---|---:|---:|---:|---:|
| None | 2.990923 | .470930 | .49025 | .62638 |
| All 51 at full weight | 2.993166 | .470532 | .48815 | .62483 |
| One shared weight (primary) | 2.990472 | .471007 | .49001 | .62628 |
| Previous shared sensitivity model alone | 3.000645 | .469183 | .51080 | .64255 |
| Five-term blend | 2.987603 | .471481 | .49805 | .62965 |
| Nine pooled coefficients | 2.984908 | .471958 | .50213 | .63110 |
| All 125 coefficients, least squares | 2.984878 | .471964 | .50067 | .62818 |
| Joint tree with sensitivity | 2.984420 | .472045 | .50039 | .62755 |
| Mean of eight shuffled trees | 2.984373 | .472053 | .50046 | .62777 |

**Primary result.** The shared weight reduced MSE by 0.000450 relative
to discarding the tail (paired 95% interval 0.000208 to 0.000693) and
0.002693 relative to restoring it in full. The gain versus deletion
is only 0.015%. This replicates a prediction about the sum of the
discarded effects. Individual signs and causal roles remain unknown.

**Secondary results.** The joint model reduced MSE by 0.006503
versus rank nine (0.005485 to 0.007521), or 0.217%. The improvement
over nine pooled coefficients was only 0.000487 (0.000024 to
0.000951). Shuffling the fine ordering within families yielded similar
results. The data give little reason to favour the specific tree.
On the archived DREAM comparison, the previous shared sensitivity
model still beats the joint model on both metrics. The upstream
evaluator independently reproduced both scores for the primary and
joint models ([output](official.txt)). No leaderboard submission.

**Rare inputs.** On 9,763 fresh inputs meeting the parent peak-frequency
rule, MSE was 3.08520 for rank nine, 3.08376 for the shared tail weight,
3.04960 for the joint tree and 3.04712 for the pooled nine-coefficient
model. The joint reduction versus rank nine was 0.03560 (0.02407 to
0.04714). The tail alone was inconclusive here. These are input-defined
subsets in one assay. They do not establish rare mechanism recovery or
transfer to other tissues.

## How much calibration data does sharing save?

An exploratory analysis after the main test used the five calibration
blocks alone. Each block served as validation once. The other four
supplied nested training samples. Ridge regularisation was chosen
by generalised cross-validation using training moments only. Both
models use the same frozen upstream predictions. Entries below are
**changes in validation MSE versus frozen rank nine**, lower is better.

| Calibration rows | Pooled 9, ridge | Full 125, ridge | Folds favouring 9 |
|---:|---:|---:|---:|
| 2,000 | +.002486 | +.003036 | 2/5 |
| 10,000 | −.002468 | −.000345 | 5/5 |
| 50,000 | −.004502 | −.002317 | 5/5 |
| 100,000 | −.004995 | −.003270 | 5/5 |
| 200,000 | −.005047 | −.004409 | 4/5 |
| 400,000 | −.005135 | −.005538 | 1/5 |

The simpler correction has an advantage at moderate sample sizes,
and the full model catches up at the largest size. See [fold-level
results](curves_folds.tsv) for the unregularised comparison too.
Training sets overlap between folds. The nine coefficients describe
only the final correction, separate from the nine retained interaction
directions in the earlier model. The original 600,000 training examples
and earlier tuning data are shared by every row. These curves do not
estimate the sample requirement for training from scratch.

## Design

Use the previous frozen prediction as an offset. The five columns of
the blend are an intercept, the centred prediction, the difference
between the shared sensitivity predictor and the offset, the second
spectral update and the update multiplied by the calibration slope
minus one. Add sums of the first nine and remaining 51 directions,
and each of those sums multiplied by the slope minus one, to get
the nine pooled columns. The full model resolves all 60 directions
individually with and without slope modulation.

The tree replaces each of the four sums with its sum and recursively
constructed contrasts. Orthogonalise in a metric estimated on 100,000
separate inputs, preserving the pooled columns first. Estimate how much
signal repeats across five more blocks of 100,000 observations by
taking cross products of their feature-response moments. Apply one
shrinkage factor per family and depth. [Reliability estimates](reliability.tsv)
include negative values before clipping. [Theory](THEORY.md) explains
the assumptions, the noise cost of a split, and the limited scope
of the seven [exact-real checks](verified.txt).

One new test set, with all 1,736,103 inputs in this study checked for
exact and reverse-complement duplication. No homology filter beyond this.
Intervals assume independent rows conditional on fitted predictors.
Secondary comparisons are exploratory and unadjusted. The archived
challenge rows were assessed previously. A session interruption after
evaluation required reconstructing the scratch files. The replay used
the original frozen parameters and data checksums. It is the same test,
not an additional independent sample.

## Reproduce

Run from a scratch copy of this directory. Follow the [spectral study](../spectrum/README.md)
for data sources, versions and layout of data/ and evaluation.py. The
optional exact-real checks use z3-solver 5.5.0.0. The working directory
must contain the frozen upstream parameters. The following replay
uses the archived weights and writes local tables.

```sh
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=2
cp ../dream_position_results.fixed.json fixed.json
cp ../spectrum/corrections.npz .
cp ../field/heads.npz ../field/gates.npz ../field/modes.npz ../field/update.npz .
sha256sum -c ../spectrum/inputs.sha256
sha256sum -c frozen.sha256
g++ -O3 -std=c++17 -fPIC -shared -fopenmp ../field/extract.cpp -o ../field/extract.so
python ../dream_scale_data.py --train data/train-*.parquet --test data/test-00000-of-00001.parquet --n 340000 --out scaled.npz
python ../spectrum/prepare.py
python ../field/split.py
python ../field/features.py
python cohorts.py
python signals.py
python test_blocks.py
python verify_math.py
python score_fixed.py
python verify_scores.py
python scaling.py
```

For a refit run python fit.py after signals.py in a separate scratch
copy. It replaces weights.npz and outputs folds.tsv and reliability.tsv.
Floating-point reductions may differ by platform. Only coefficients,
code, checksums and aggregate results are tracked.
