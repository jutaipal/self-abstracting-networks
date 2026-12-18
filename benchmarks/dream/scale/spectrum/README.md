# A spectral residual improves the DREAM promoter model

18 December 2026. See [frozen protocol](PROTOCOL.md),
[derivation](THEORY.md), [all results](results.tsv) and
[paired uncertainty](paired.tsv). The primary model and its validation
choices were committed at ee359be9 before the fresh evaluation.

## Results on measured yeast expression

| Model | Fresh MSE | Fresh Pearson squared | DREAM Pearson score | DREAM Spearman score |
|---|---:|---:|---:|---:|
| 1–5 word ridge | 3.32093 | .40620 | .32789 | .54422 |
| Positional PWM | 3.28755 | .41215 | .37587 | .56321 |
| Validation blend of those two | 3.21505 | .42507 | .37218 | .57128 |
| Spectral fit alone | 3.41194 | .38994 | .36247 | .57514 |
| PWM + 1–5 word residual | 3.17044 | .43333 | .40180 | .59025 |
| PWM + span-8 flat penalty | 3.21071 | .42583 | .39835 | .58603 |
| PWM + span and degree penalties | 3.14517 | .43760 | .41842 | .60801 |
| Also separate strand symmetry | 3.13751 | .43898 | .42448 | .61320 |
| Also fit positional slope (primary) | **3.12904** | **.44049** | **.42590** | **.61499** |

300000 training, 20000 validation, original 20000 random holdout, 71103
designed inputs, then 50000 separately sampled intact constructs from the
previously unused HF validation shard. The new set excludes exact and
reverse-complement overlap with all 411103 prior inputs. No homology
filter beyond this. One source experiment, one train split. The new set
is an independent check within the same assay. It has now been scored.

Primary paired MSE change on the fresh set is -0.15851 against positional
PWM (approximate 95% interval -0.17083 to -0.14618), -0.04139 against
the short residual (-0.05291 to -0.02987). These normal intervals treat
held-out rows as independent and condition on fitted predictors. They
exclude training variability and systematic assay effects.

The original random holdout Pearson squared moves from .41432 to .44118.
On archived private subsets, squared correlations for differences move
from .25709 to .30049 for SNVs, .58229 to .67769 for motif perturbations
and .43961 to .53075 for motif tiling. Tiling is slightly better without
the last slope (.53355). High and low subsets remain weak (.03091 and
.01578). This local retrospective evaluation uses the official score
formula. Previous work has consulted the designed set. No submission or
leaderboard rank. The original evaluation.py independently reproduced
both weighted scores within 1e-10 using the same float32 parquet labels.
All index sequences were checked, including both endpoints of pairs.
The initial evaluation code reused the key random_r2 for two fields.
The final table separates random_r2 and subset_random_r2. This reporting
fix changes no prediction, selection or composite score.

## What changed

Start from the existing 50-motif positional readout frozen at fef543f3.
Estimate how much residual signal repeats across halves of the training
set within groups of patterns defined by span, number of participating
bases and strand symmetry. Fit their coefficients jointly with a separate
shrinkage strength per group. Then fit a signed linear position trend
through span six to the remaining errors. All stages use training labels
for fitting and validation labels to pick the noise scale. Base model
training predictions are in-sample, so residual cross-products are
heuristics. This is a statistical implementation of selective sharing.
There is no discrete graph rewrite or direct demonstration of rare
mechanism recovery. A simple short residual explains much of the gain.

The additional coefficient vectors have lengths 49152 and 3072. The
checkpoint is about 390 KiB compressed. No claim of better inference
speed or smaller model. The uniform reference is an approximation.
The nonuniform product reference did not improve fresh prediction.
The logical next test is cross-fitted residuals and selective interactions
between independently learned patterns, with another untouched cohort.

## Reproduction

In a fresh checkout run from this directory. Python 3.12, NumPy 2.3.5,
SciPy 1.17.0, scikit-learn 1.8.0, pandas, pyarrow 26.0.1, g++ and OpenMP.
Use a scratch copy for reruns. Scripts replace local result files.

Data and scoring provenance:
[Random Promoter DREAM Challenge](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/tree/f7b2e197f673319aaae3ef460b7f9980f74304af),
[paper](https://doi.org/10.1038/s41587-024-02414-w),
[processed data](https://zenodo.org/records/10633252),
[parquet mirror](https://huggingface.co/datasets/HuggingFaceBio/random-promoter-dream-2022/tree/095ecf8da1e69d70c21812af809df7b19c7d8a84/supervised).
No sequence data, labels or prediction vectors are included. Copy
the four supervised parquet files into data/. Copy test_subset_ids/
and public_leaderboard_ids/ from the official data directory into
data/ and prixfixe/evaluation.py into the working directory. The original
data loader is in the parent folder.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
sha256sum -c inputs.sha256
cp ../dream_position_results.fixed.json fixed.json
g++ -O3 -std=c++17 -fPIC -shared -fopenmp predict.cpp -o predict.so
python test_spectrum.py
python ../dream_scale_data.py --train data/train-*.parquet --test data/test-00000-of-00001.parquet --n 340000 --out scaled.npz
python prepare.py
python short.py
python replay.py
python fit.py
python calibrate.py
python controls.py
python extend.py
python freeze.py
python evaluate.py
python verify_official.py
python checkpoint.py check
```

For replay alone compile predict.so as above and call checkpoint.infer
on batches of uint8 arrays shaped (n,80) in A,C,G,T order coded 0–3,
passing the parsed parent dream_position_results.fixed.json and
np.load('corrections.npz',allow_pickle=False). The bundled corrections
replayed 10000 random inputs to absolute tolerance 1e-10. To export
a new archive from fitted parameters use python checkpoint.py export.
The validation log includes the extended flat-control sweep. Numerical
rounding and hashes can differ across platforms.
