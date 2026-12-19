# Which interactions are worth keeping?

19 December 2026. [Frozen plan](PROTOCOL.md) at
[5f5e45cd](https://github.com/jutaipal/self-abstracting-networks/commit/5f5e45cd4db0c5a92b416e8308b3e1a19301cdc4)
before evaluation. [Theory](THEORY.md) · [All scores](field_scores.tsv) ·
[Paired differences](field_paired.tsv) · [Official scorer replay](official.txt).

**A few shared interactions improve prediction of random promoters.**
The best archived challenge scores came from a simpler model in which
the slope of one response curve modulates many feature effects.
The difference between these two results is worth pursuing.

## Measured expression

All models start from the [frozen spectral predictor](../spectrum/README.md).
It used 300,000 training rows. Added models use another 300,000 for fitting
and 25,000 for tuning. Each row below marked + uses the same second
spectral update, called refresh in the tables. The new test set has
100,000 intact promoters and no exact or reverse-complement overlap
with earlier rows in this study. No broader homology exclusion. One
split, same yeast assay. The previous model is rescored on this set.

| Model | New MSE | Pearson squared | DREAM Pearson score | DREAM Spearman score |
|---|---:|---:|---:|---:|
| Frozen | 3.15772 | .44092 | .42590 | .61499 |
| Frozen + | 3.13650 | .44468 | .43258 | .62238 |
| Calibration + | 3.05340 | .45939 | .50073 | .63739 |
| Additive + | 3.01696 | .46585 | .49824 | .63513 |
| All motif pairs + | 3.00621 | .46775 | .48320 | .62961 |
| Random projection + | 2.99934 | .46898 | .49521 | .63584 |
| Full spatial quadratic + | 3.00130 | .46865 | .48815 | .62483 |
| **Rank nine + (primary)** | **2.99892** | **.46907** | .49025 | .62638 |
| Shared slope + | 3.01396 | .46639 | .50862 | **.64484** |
| Shared slope with slope-scaled update | 3.01378 | .46642 | **.51080** | .64255 |

The total MSE reduction of 5.03% includes additional data and calibration.
The primary comparison holds the data and update fixed. Rank nine reduces
MSE by **0.01804** versus additive (0.60%, paired 95% interval for the
reduction 0.01479 to 0.02129). Relative to full spatial the reduction is
0.00238 (0.00080 to 0.00397). Relative to a single random projection it
is 0.00043 (−0.00201 to 0.00286). The latter leaves the benefit of the
specific grouping unresolved. Intervals assume independent held-out rows
conditional on fitted models. Secondary comparisons are exploratory,
without multiplicity adjustment or uncertainty over training splits.

### Rare inputs

13 of the 50 frozen channels met the predeclared frequency rule in
[the protocol](PROTOCOL.md). On 4,055 test rows with at least one such
strong match, MSE fell from 3.50794 frozen to 3.16627 additive + and
3.12421 rank nine +. The incremental reduction was 0.04206 (0.01169 to
0.07243). On the remaining rows it was 0.01703 (0.01389 to 0.02016).
The intervals do not establish a larger gain on rare rows. All motif
pairs + reached 3.12273 on the rare subset, effectively tied. These
are input-defined groups. The assay provides no mechanism labels for
this test and no evidence of tissue transfer.

### The archived DREAM comparison

The candidate fixed by validation MSE improves both challenge scores
over frozen but trails additive + on both. The slope models lead these
retrospective comparisons. The slope-scaled variant raises SNV
difference Pearson squared from .30049 frozen to .42041, and motif
perturbations from .67769 to .84376. Rank nine does better at tiling
(.65028 against .62726). Ranking within the high-expression subset
remains poor, with Spearman .036 for the slope-scaled variant.

The upstream evaluator reproduced both weighted scores within 1e-10
for all three replayed models using the checked parquet labels. These
designed data have been consulted before. Choosing between variants
on them is exploratory. No submission or leaderboard claim.

## Model and interpretation

1. Decompose the frozen score into four spatial bins of 20 positions
   and 15 channels. One carries short-word contributions, two carry
   positive and negative motif contributions, and twelve split the two
   spectral fits by strand parity and three interaction-degree ranges.
   Motif contributions use match centres, maxima use their first
   maximiser and spectral terms use their anchor. These conventions
   preserve the total. Replay error was below 2e-13 on 4,004 examples.
2. Fit ridge corrections on the second sample. Calibration uses the
   frozen score, its square and hinge functions. Additive also includes
   individual motif contributions, peak and total responses, transforms
   of them and the 60 bin values. The term additive refers to this
   correction conditional on the calibrated score. The first stage
   itself already contains nonlinear features.
3. Add all 120 products of the 15 global channels including squares,
   plus 120 in each of four bins. Collapse this fitted quadratic into
   signed squares using the training covariance. [Validation](rank.tsv)
   picked nine of 60 directions, with 83.3% of the Gaussian reference
   energy. This concerns the interaction term only. It is no claim that
   the entire predictor has nine parameters. The random control uses
   120 products of 15 random projections of the 60 bins. The all-pairs
   control uses 1,225 distinct motif pairs alongside the additive terms.
4. A competing model multiplies the additive feature responses by a
   unit-width secant of the calibrated score. This lets many features
   share a single measure of response sensitivity. The second spectral
   update fits the frozen residual in parallel with each correction.
   Both use the same second training rows. Their sum has no fitted
   blending weights. See [ridge tuning](tuning.tsv), [slope tuning](gate.tsv)
   and [update tuning](refresh.txt).

**What was discarded?** A [post hoc check](tail.tsv) on the same test
set shows that the discarded 51 directions together align positively
with the remaining error (0.001534), but their mean square is 0.005451.
Twice the alignment falls short of the mean square. This exactly explains
why removal helps. The best descriptive multiplier on these test rows
is 0.28. It was never used for prediction. This motivates learning soft
shrinkage on independent training folds. The next test should learn
directions in one fold, measure their residual alignment in another,
and compare with multiple random projections. Keep the shared-slope
control and evaluate changes as well as levels on untouched data.

## Reproduce

Use a scratch checkout in this directory. The [parent study](../spectrum/README.md)
lists versions, source links and data layout. Supply data/ and evaluation.py
here as described there. No raw sequences, labels or prediction vectors
are included. The commands use local working files and overwrite result
tables during a rerun.

```sh
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=5
sha256sum -c ../spectrum/inputs.sha256
cp ../dream_position_results.fixed.json fixed.json
cp ../spectrum/corrections.npz .
sha256sum -c frozen.sha256
g++ -O3 -std=c++17 -fPIC -shared -fopenmp ../spectrum/predict.cpp -o ../spectrum/predict.so
g++ -O3 -std=c++17 -fPIC -shared -fopenmp extract.cpp -o extract.so
python test_algebra.py
python ../dream_scale_data.py --train data/train-*.parquet --test data/test-00000-of-00001.parquet --n 340000 --out scaled.npz
python ../spectrum/prepare.py
python ../spectrum/replay.py
# Reconstruct earlier predictions for the designed-set consistency check.
python - <<'PY'
import numpy as np
import sys
sys.path.insert(0,'../spectrum')
from spectrum import Pooled
x=np.load('x.npy')
p=np.load('corrections.npz')
for key,k,tilt in [('residual',8,False),('position_slope',6,True)]:
    np.save(key+'.npy',Pooled(x,k,tilt).forward(p[key])+p[key+'_bias'])
PY
python split.py
python features.py
python check.py
# Skip these four fitting commands for replay with archived parameters.
python refresh.py
python fit_field.py
python gate.py
python compress.py
python assess.py
python replay_field.py
python verify.py
python tail.py
```

For prediction alone compile extract.so, supply fixed.json and
corrections.npz alongside the four archived second-stage NPZ files
and call replay_field.replay on batches of encoded 80-column uint8
arrays in A,C,G,T order (0 through 3). The rank-nine path evaluates
only the nine selected directions. The full basis is saved for audits.
Keep the archived files separate from refits. Floating-point rounding
and archive hashes may vary with the numerical libraries.
