# DREAM: scale the contrast spectrum and calibrate the assay

2026-12-19. Follow-up to the assay ablation and contrast-spectrum studies.
Parent: dream-assay-ablation at 0ac8ac502701301f2f14aa009616c7ee80c319c8.
Hypothesis: nonlinear response calibration and sequence signal recovery make
separable contributions to benchmark accuracy; increasing data should improve
the latter without changing the interpretation of the former.

## Results

The same 50 leashed-PWM positional model is frozen throughout. The existing
300k spectrum is replayed without refitting. At 600k and 1M, only the
matrix-free span-8 contrast residual and span-6 positional tilt residual
are fitted. All four noise selections are 4 (from 1, 4, 16 on original 20k
validation). The two stage fits at each size share a shuffled training set.
No evaluation targets are accessed by replay or fitting scripts.

| Model | private weighted Pearson (weighted r²) | private SNV r² | new 50k MSE | SNV sign accuracy |
| --- | ---: | ---: | ---: | ---: |
| positional300 raw | .375869 | .257090 | 3.322783 | .658581 |
| spectrum300 raw | .425900 | .300492 | 3.172308 | .679631 |
| spectrum300 fit CDF | .495998 | .400919 | 3.087881 | .679631 |
| spectrum600 raw | .435770 | .308165 | 3.147501 | .683716 |
| spectrum600 fit CDF | .510451 | .413212 | 3.062163 | .683716 |
| spectrum1000 raw | .442288 | .313079 | 3.133374 | .684794 |
| spectrum1000 fit CDF | .520346 | .422035 | 3.047139 | .684794 |

The monotone four-parameter CDF improves 1M SNV r² by 34.8% relative,
without changing any of 39,904 SNV signs. Calibration improves the fresh
MSE by -0.086235 (paired row-wise nominal 95% interval -0.095511 to
-0.076960); scaling raw spectrum from 300k to 1M improves MSE by -0.038934
(-0.045300 to -0.032567). Scaling also improves SNV sign accuracy by
0.52 percentage points. The calibration makes a much larger contribution
to the private weighted score than this increment in training data.
The affine control preserves correlation, and does not improve fresh MSE.
Fixed-CDF also improves the score: 1M gives .513678, SNV .412833.
Span-6 tilt makes a modest additional contribution over span-8 alone.

Calibration is not evidence of misconduct; it is a validation-trained
monotone observation map, and genuinely improves independent sequence-level
prediction in the same assay. It cannot improve order or variant direction.
The result does not demonstrate that it is a mechanistic model of the
assay, that the score gap to winning deep models is explained by calibration,
or that learned residuals are biological causal mechanisms. Next: fit nonlinear
site interactions and promoter-position effects on a separately reserved
validation set; assess whether variant direction improves.

## Cohort and analysis

Original training 300k, original validation 20k, original random test 20k;
the additional 700k rows are drawn from the pinned HF training shards.
600k is a nested subset of the 1M; 300k original spectrum used its original
split/tuning, so comparison is not a strictly controlled single-variable
re-fit. Reserve 50k new confirmation rows from the pinned HF validation
shard before sampling additional training. Deduplicate central 80bp sequence
and reverse complement. Reconstruct and exclude known prior frozen cohorts
(original, spectrum, field, assay and replication splits; 1,751,207 distinct
keys). See cohorts.py and split_manifest.json for seeds and exact array hashes.
This is not a homology-disjoint or independent biological-assay holdout,
nor does it exclude datasets outside the explicitly reconstructed cohorts.
The original validation and official designed labels were used in prior
studies, so private leaderboard scores are retrospective, not blind or live
submissions. The new 50k outcome was not used for this fit/selection.
Confidence intervals reflect paired row-wise sampling only, not model or
cohort selection uncertainty. Designed score uses the parent subset and
public/private reconstruction, not raw expression MSE.

The affine, fixed Gaussian CDF (center and width from the original training
labels, positive affine fit on validation), and fitted Gaussian CDF
a+b*Phi((x-c)/d), b,d>0, are fit for every frozen predictor. All trials
are reported in scores.tsv, paired.tsv and snv_diagnostics.tsv.
Group energy, all CG trials/residuals, calibrated parameters and final
coefficients are also archived. CG relative residuals all below 1e-5,
10–27 iterations. Matrix-free operators match parent sparse lookup,
forward, adjoint and dot-product identity. Original model validation MSE
and 300k official scores replayed to archived tolerance.

## Reproduce

Run inside this directory on Linux with g++ and OpenMP. Environment:
NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, pyarrow 26.0.1.
The parent data and model dependencies are intentionally not duplicated in
Git; prepare them from the pinned sources and parent files:

```sh
bash fetch_inputs.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
g++ -O3 -shared -fPIC -fopenmp predict.cpp -o predict.so
g++ -O3 -shared -fPIC -fopenmp pooled.cpp -o pooled.so
python fast_pooled.py
python cohorts.py
python base_predictions.py
python fit_scale.py
python score_scale.py
python replay_scaled.py --check
```

For inference only, copy fixed.json and build predict.so/pooled.so as above;
parent spectrum.py and replay.py are needed. The fitted weights are
scaled_corrections.npz, calibration parameters calibration.json. Run
python replay_scaled.py --input encoded_sequences.npy --out predictions.npy
for the calibrated 1M model. Input is N x 80 uint8 (A,C,G,T=0,1,2,3).
The checkpoint and fit parameters are paired; if refitting, both are
overwritten. Timings in solver_trials.tsv exclude data/cohort preparation
and report solver plus prediction per trial; not a hardware benchmark.
