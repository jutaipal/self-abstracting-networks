# Predictive theory: related tasks, multiple objectives, reliable evidence

Developed in response to the request for analytic and numerical theory
with the public EPIC competition's statistical evaluation in mind.
Main research aim: choose abstractions that improve independent prediction,
not just reduce computation. All numerical data are synthetic real-valued
matrices, normal means, or simple label distributions. No actual
competition data, sequence models, model submissions, or real competition
score improvements are claimed. The official two-objective metric
definitions are at https://epic.autosome.org/docs/performance-evaluation-metrics.
The formal results and restrictions on their interpretation are in THEORY.md.

## Reproduction

Python 3, NumPy, SciPy, scikit-learn, SymPy (for algebraic checks).
One BLAS thread recommended.

```sh
OPENBLAS_NUM_THREADS=1 python rank_geometry.py --out rank_results
OPENBLAS_NUM_THREADS=1 python hierarchical_risk.py --out sharing_results
OPENBLAS_NUM_THREADS=1 python hierarchical_risk.py --blend --first 73601 --out sharing_fresh
OPENBLAS_NUM_THREADS=1 python objective_projection.py --out projection_results
OPENBLAS_NUM_THREADS=1 python block_evidence.py --out block_results
python verify_identities.py
```

The per-condition gzipped sharing ledgers and compressed projection ledger
are lossless copies of the per-run results (sharing split by condition).
All means and manifests are plain TSV/JSON. Data are paired across
methods, observation budgets, and synthetic conditions within seeds;
numbers of method-condition rows are not independent replicates.

## PT001: two-objective rank conflict, including theorem

For independent Bernoulli labels, expected average precision is maximized
by sorting descending probability of presence (proved via adjacent
swaps, also exhaustively tested on 12 independent five-item examples).
For continuous positive magnitudes, population conditional Spearman
is maximized by ranking expected conditional outcome rank, under
continuity and no-tie assumptions. Opposite orderings imply conflict
for a single score, even with perfect knowledge.

Synthetic oracle-predictor sweep: 12 seeds, 20,000 samples each,
about 14.7% positives. Label occurrence depends on one Gaussian latent
coordinate, conditional continuous positive magnitude on a second.
Correlations -.7, 0, .7. Use rank-normalized oracle presence and magnitude
scores, describe intermediate mixtures (no held-out winner selection,
no trained predictor). With latent correlation zero:

| Scalar ordering | AP | Spearman among positives |
|---|---:|---:|
| Magnitude only | .147 | .847 |
| Equal rank mixture | .313 | .701 |
| Presence only | .488 | .002 |

With latent correlation -.7, presence-only achieves .490 AP but -.523
conditional Spearman; magnitude-only achieves .094 AP and .828
conditional Spearman. With +.7, objectives agree more but are not
identical. This demonstrates objective geometry, not practical
performance on the competition. Actual dense tied ranks may differ
from the continuous theorem.

## PT002: finite-task hierarchical sharing

Five generic tasks, 96 coefficient directions, 12 observable blocks
of eight. Task coefficients have shared means and different deviation
variances. Per-task/per-block measurement uncertainty varies. Model sees
two unbiased independent noisy coefficient estimates. Their difference
estimates noise in the merged estimate. Pooling estimates variability
between tasks, subtracts measurement variance, truncates at zero.
The reference excludes the target task, and the exact risk-optimal
fixed mixing rule accounts for **uncertainty in that finite reference**.
Compare local-only, complete pool, global shrinkage, block shrinkage
(leaving the coordinate out of its hyperparameter pool),
coordinate-level variability estimate, random-block control, a global
validation-weight baseline, known covariance oracle, and unfair known
shared mean oracle. Orthogonal coefficient-estimate simulation, not
actual learned feature identities.

Three conditions: structured (block variability homogeneous), scrambled
(block metadata no longer identifies true variability), task_clusters
(correlated deviations). Paired observation budgets n=50,200,800; variance
scales inversely with n. First 200-seed set 73101–73300.

Structured n=200:
| Method | Coefficient error | Contrast-weighted error | Worst-task error |
|---|---:|---:|---:|
| Local | .0594 | .0499 | .1359 |
| Complete pool | .1660 | .4241 | .2121 |
| Global shrinkage | .0449 | .0580 | .0897 |
| Coordinate shrinkage | .0361 | .0409 | .0686 |
| Block shrinkage | .0325 | .0387 | .0585 |
| Random block | .0547 | .0852 | .1094 |
| Known covariance | .0290 | .0364 | .0514 |

Grouping variability is helpful when metadata are correct. When
scrambled, block .0509 versus coordinate .0353; wrong pooling hurts.
Random grouping also affects the noise estimation, not merely the
deviation-variance estimate. Local weight averages .412 for invariant
directions and .799 for variable directions under block sharing; known
covariance .291 and .801. The local weight for invariant directions
is not zero because the reference is uncertain.

### Fresh test of validated sharing fallback

After inspecting the above, compare global validation interpolation of
block and coordinate estimators, leave-coordinate-out block interpolation
with small shrinkage toward global, discrete global choice. All use the
same independent validation coefficient observations already available
to the validation-global baseline. Freeze before fresh 200 seeds
73601–73800. At n=200:

| Method | Structured | Scrambled | Task clusters |
|---|---:|---:|---:|
| Local | .0591 | .0594 | .0596 |
| Block EB | .0328 | .0508 | .0329 |
| Coordinate EB | .0363 | .0353 | .0356 |
| Global validation blend | .0327 | .0353 | .0324 |
| Blockwise blend | .0336 | .0375 | .0335 |
| Validated discrete choice | .0333 | .0354 | .0333 |
| Known covariance oracle | .0293 | .0284 | .0291 |

Global one-scalar validation blend nearly matches the better prior
choice in each condition. More per-block mixing parameters do not help
here. Differences such as .0327 vs .0328 should not be interpreted as
statistically meaningful without paired uncertainty analysis.
Validation data are extra independent noisy coefficient estimates; methods
using it have extra information relative to fixed EB choices. No
genome or nonlinear model claim; unknown feature identity and learning
the groups themselves remain open.

## PT003: objective geometry changes the preferred subspace

120 seeds (73301–73420). 48 orthogonal coefficient directions, 12 strong
broad features, 12 weaker contrast-active directions, 24 null. Training
OLS noise represented by two independent sufficient estimates, n=64,
256,1024; sigma=3. Test pairs grouped into 80 independent held-out blocks,
eight pairs each. Pair features share broad component. Diagonal
test geometries known by construction and provided to relevant methods.
Retain exactly ten coordinates (or 48 for full model). Train rank uses
unbiased signal-energy proxy minus estimation variance and geometry weight,
or separately cross-replicate proxy. Theoretical oracle knows true
coefficients for ranking, not fitting. Evaluate independent block pairs
and analytic expected risks.

n=256:
| Method | Analytic level risk | Analytic contrast risk | Small directions retained |
|---|---:|---:|---:|
| Level priority | 2.236 | .915 | .03 |
| Contrast priority | 8.024 | .678 | 6.76 |
| Balanced priority | 3.118 | .917 | 1.39 |
| Cross-replicate balanced | 3.112 | .912 | 1.38 |
| Unrestricted 48 coefficients | 1.059 | .516 | 12 |
| Oracle level subspace | 2.024 | .913 | 0 |
| Oracle contrast subspace | 9.181 | .453 | 10 |

The held-out observations support the same conclusions (see means.tsv).
**Compression is not intrinsically beneficial**: unrestricted learning
wins both individual risks over the fitted restricted methods at this
sample size. The cap was deliberately below the number of true directions.
At n=64, level-priority improves normalized balanced risk 6.111 vs 6.866
for full, but does not improve level risk itself. At n=1024 full wins
strongly. This is desirable falsification of excessive abstraction:
retain supported small directions when statistical support permits.
Cross-replicate ranking does not systematically beat corrected pooled
ranking. The exact variance formula is for fixed projection, whereas the
fitted selection is adaptive and its empirical risk includes selection cost.
Paired differences are a numerical analogue, not the literal EPIC metrics.

## PT004: independent validation blocks and replicate noise

8,000 simulated replicates of one fixed Gaussian paired-loss contrast,
16 independent blocks each of 32 mutually correlated rows, ICC=0,.1,.5,.9.
Compare one-sided nominal 5% t tests treating rows as independent versus
using the actual block means. Under the null:

| ICC | Row-based false acceptance | Block-based false acceptance |
|---|---:|---:|
| 0 | .052 | .051 |
| .1 | .203 | .049 |
| .5 | .340 | .047 |
| .9 | .380 | .051 |

At ICC .5 the effective mean sample size is about 31, not 512.
For true gain .25, block-corrected power is only .372 at ICC .5,
revealing that correlated replication cannot replace genuinely
independent observations. This is inference for one fixed contrast
under Gaussian equal-block assumptions, not a guarantee for repeated
model selection or AUPRC/Spearman directly.

Also test fixed prediction squared-risk estimator based on cross-product of
independent noisy replicate residuals. True risk .4, raw noisy mean-label
risk .900, cross-risk .400 at zero replicate error correlation.
At correlation .3 cross-risk .700 (the extra .3 covariance);
at correlation .8 cross-risk 1.201. Replicate noise subtraction does not
change **differences** in squared loss between fixed predictors evaluated
on identical rows; its candidate-independent correction cancels. See
THEORY.md for the exact identities and their limits.

## Formalization

THEORY.md gives proofs of fixed-projection risk, exact finite-reference
shrinkage and covariance correction, expected AP adjacent-swap optimality,
continuous conditional Spearman ordering (rearrangement), replicate
risk and block variance identities. SymPy independently checks five
scalar algebra identities exactly. Lean source is a draft,
not machine-checked in this environment because Lean/Mathlib unavailable.
This is not a formal proof about a deep learning network or a live
challenge.

## Research priority

1. Predictive geometry and objective-aware abstraction: assess both
   objectives separately. The dimension and effect of a representation
   depend on what it must predict.
2. Learn reliability-dependent sharing and its uncertainty from independent
   evidence, with fallback when an assumed abstraction is wrong.
3. Count independent evidence rather than redundant rows; guard structural
   edits with honest held-out groups.
4. Focus next on learning the representations and their variance strata
   rather than assuming them. No claim that these numerical experiments
   improve actual competition results yet.
