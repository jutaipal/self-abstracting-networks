# DREAM assay-response ablation — 2026-12-19

**Question.** How much can an assay-aware observation head improve prediction without discovering any new regulatory features? Prompt: “OK, try that,” in response to a proposal for matched measurement-quality, FACS likelihood, and calibration ablations. Audit motivated by the original Autosome.org and BHI submissions; not an allegation of competition misconduct.

## Protocol

- Original exact 300,000 train / 20,000 validation / 20,000 test split of the 6,065,325 HF training rows, reconstructed with the existing sampling code and seed 1729. All 71,103 designed test sequences disjoint in exact or reverse-complement sequence. A new 50,000 random confirmation set from HF validation uses seed 9068; excludes all original split/design sequences and the prior *spectrum* confirmation sample (seed 9067). We do not claim independence from every unrelated experiment using HF validation.
- 50 frozen leashed effective PFMs + 1–3-mer counts (134 features). Training-only standardization. Native features tested against NumPy transparent direct scan; frozen PWM validation MSE reproduces 3.37711 and private score reproduces 0.35400. The prior fixed positional predictor is replayed separately (no biological parameters fitted). All source data checksums matched the archived spectrum inputs; official subset row sequences and counts verified.
- Integer-expression proxy for singleton status is used only on **training** rows. In the validation and all test predictors the indicator is zero. High-quality proxy (noninteger target) strata are computed only for evaluation; integer labels can arise from other measurement situations, so this is not confirmed actual cell count.
- Matched linear ridge (penalty 100); weights 1 for noninteger and .5, .25 or 0 for integer. Conditional ridge has a main readout and a singleton-specific interaction penalized by 10000 (intercept 100); only main readout used at inference. BHI-style Gaussian-CDF maps scalar predictions using training expression mean and SD and an affine recalibration fit on validation; alternative four-parameter monotone CDF fit to validation MSE. Apply both to archived maximum and positional models, refitted and conditional ridge.
- FACS transformation exactly follows original `shift=.5, scale=.5` soft targets: differences of a normal CDF at 1,...,17 with tails pooled into outer bins. This is an approximation, not a true observed histogram likelihood. Test a one-latent ordinal KL head with learned width (and the two-quality-stratum variant), and a free 18-logit head with 2430 or 2448 coefficients. For the latter compare MSE of expected bin to soft-label cross entropy (equivalent to KL up to fixed target entropy) with identical initialization, architecture and regularization. Same 55 L-BFGS iteration cap; not converged. Ordinal models limited to 80 iterations, also not converged. This is a compute-budget pilot rather than an optimality comparison.
- Fit and write all predictions without opening the evaluation label file; separate scorer reads labels and checks private indices. No official labels used to select or fit any parameters. Designed sequences are **exploratory** (previously assessed repeatedly); no official submission. Primary fresh evaluation reports random MSE and approximate paired normal intervals conditional on fitted models. Pair-based design correlations (including 39,904 SNV differences) are descriptive, not independent-observation confidence intervals.

## Findings

| Frozen/readout model | Validation MSE | Fresh MSE | Private weighted Pearson (r²) | SNV r² | Motif tiling r² |
|---|---:|---:|---:|---:|---:|
| Original leashed PWM | 3.37711 | 3.42994 | .35400 | .25680 | .32208 |
| Refit linear PWM | 3.34971 | 3.39855 | .35824 | .25951 | .33000 |
| Refit linear + learned CDF | 3.26263 | 3.32093 | .40920 | .33449 | .38899 |
| 18-bin MSE | 3.15332 | 3.22966 | .41850 | .33191 | .45450 |
| 18-bin KL | 3.24309 | 3.31028 | .38942 | .29765 | .40836 |
| 18-bin MSE, quality | 3.31566 | 3.37962 | .41708 | .33536 | .43728 |
| 18-bin KL, quality | 3.31739 | 3.37048 | .38782 | .29469 | .39415 |
| Frozen positional | 3.26680 | 3.30897 | .37587 | .25709 | .43961 |
| Frozen positional + fixed CDF | 3.19936 | 3.24124 | .42368 | .32752 | .49419 |
| **Frozen positional + learned CDF** | **3.19062** | **3.23679** | **.43200** | **.33907** | **.53135** |

All 21 conditions (including unsuccessful ones) in scores.tsv/scores.json. Weighted Pearson is mean of subset Pearson r² under official weights, not whole-set r². Winner approximate private .82 / SNV .73 from paper Figure 1 (see parent DREAM_LEADERBOARD_README.md), trained on all 6.7M examples with a far larger network. 

1. Calibration alone increases positional score by **.05613** points; SNV r² .25709 → .33907 (+31.9% relative), motif tiling .43961 → .53135. This accounts for ~12.6% of positional-to-winner weighted gap, not all of it. The fitted mapping is 7.807325 + 6.419231 Φ((f(x) - 10.965117)/2.003840), monotonically increasing. All 39,904 private SNV sign predictions are identical before/after; sign accuracy remains 65.86%. The improvement is specifically effect magnitude calibration (not discovery of additional sequence features). Fresh paired MSE delta -0.07218 [approx. 95% CI -0.08106,-0.06331], so it improves random-sequence error as well.
2. Downweighting/discarding integer labels fails to improve shared-model overall scores. 58.09% of train labels are integer, the group means differ (11.654 vs 10.564) and the distributions differ. Noninteger-only refit improves fresh noninteger-proxy MSE from 3.54864 to 3.32443, but whole fresh MSE worsens 3.39855 → 3.58641. Conditioning changes domain; high-quality stratified improvement cannot be equated with better generalization overall.
3. Matched no-quality 18-bin MSE beats the KL objective on fresh MSE by 0.08062 [0.06914,0.09209] (KL minus MSE) and on official score by .02908. Both increase capacity compared with a single scalar linear head; the head itself can be valuable. With quality, fresh MSE differences are inconclusive [-.02211,.00382], while MSE has higher exploratory private score. These optimizers are not converged; no general claim about LegNet's end-to-end training.
4. Best exploratory weighted score .432 remains well short of .82; a .056 gain from calibration is substantial but does not establish that most of the winning advantage is assay-specific. Refit 18-bin MSE is best on fresh random MSE among tested models. Further work should apply the calibrated link to higher-capacity fixed-feature models, separately assess latent biological sign and magnitude/measurement accuracy, expand the train set, and obtain independent experimental assays.

## Reproduce

Tested Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, pyarrow 26.0.1, g++ OpenMP. No torch required. On the new branch from `benchmarks/dream/scale/assay`:

```bash
bash fetch_inputs.sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python -u prepare_assay.py
OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=1 python -u fit_assay.py
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python -u fit_position.py
OPENBLAS_NUM_THREADS=1 python -u score_assay.py
```

The feature cache took ~19s including fresh split and native check, the principal fit ~144s, in a 9-core CPU environment. Do not commit third-party data or feature/prediction caches. The small fitted parameters are in models.json/position_fit.json; fit_manifest.json records convergence and validation metrics. Scores.tsv and paired.tsv plus snv_calibration.json archive the evaluation.

## Sources

Rafi et al., Nature Biotechnology, DOI [10.1038/s41587-024-02414-w](https://doi.org/10.1038/s41587-024-02414-w); Penzar et al., Bioinformatics, DOI [10.1093/bioinformatics/btad457](https://doi.org/10.1093/bioinformatics/btad457). Original [Autosome train parameters](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/blob/main/dream_submissions/autosome.org/code/train.sh) and [BHI CDF postprocessing](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/blob/main/dream_submissions/BHI%20-%20dream%20challenge/code/src/postprocess.py). These approaches are published assay-aware modeling/calibration. Original Autosome test script uses the bin column to derive singleton status, so do not run it against subsequently labelled input; our predictor hardcodes zero and never uses evaluation labels as features. There is no evidence here that original contestants used hidden test labels.
