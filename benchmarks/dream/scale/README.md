# DREAM scale-up: feature-first PWM stringency and 10% leash (2026-12-18)

User prompt: "scale the dream experiment, and try simple network on top of the PWMs with single free alpha parameter (check earlier chats and repos) and PWMs on a leash that can adjust 10% per column (also from earlier I think)."

### Data and split

- Source: Random Promoter DREAM Challenge 2022 ([Zenodo 10633252](https://zenodo.org/records/10633252); [paper](https://doi.org/10.1038/s41587-024-02414-w)), CC BY 4.0. Downloaded processed parquet from [HuggingFaceBio/random-promoter-dream-2022](https://huggingface.co/datasets/HuggingFaceBio/random-promoter-dream-2022/tree/095ecf8da1e69d70c21812af809df7b19c7d8a84/supervised), using both train shards (3,032,663 + 3,032,662 rows) and designed test (71,103); HF validation shard was not used.
- SHA256 train-00000-of-00002.parquet: 00b6cdfe2511f8ed4769c56fb10734e64ad1d9ec6d127ff0af02d7375d6bbea9
- SHA256 train-00001-of-00002.parquet: 8c5e3fe6697b3ec282193e2a617eaf489e8f9a8a925388c457f4310f2fbecca8
- SHA256 test-00000-of-00001.parquet: 9d89aac2e8b9dd64ff2ef09644efcc475ff68dec4f7952ccb23328bcf5566695
- Sample across all streamed chunks; intact 110 bp constructs with exact flanks only, trim central 80 nt, finite target, ACGT only. Random seed 1729, deduplicate exact/RC, shuffled order. First 300,000 train, next 20,000 validation, final 20,000 random test. All 71,103 designed sequences retained and disjoint in exact/RC sequence from sample. No test labels used for fitting/discovery/checkpoint selection. No third-party data committed.
- Official designed labels have different units (test mean 0.158, SD 0.755 vs training sample mean 11.198, SD 2.379), so report Pearson r² and Spearman, not uncalibrated MSE. **Whole-set designed Pearson r² is not the official weighted DREAM score.** Do not compare directly with the published leaderboard.
- One split, one random seed, no confidence intervals; designed data include related sequences. Do not use observed performance to claim statistical significance. No full-data training yet.

### Model and constraint

Motifscan pinned commit `1ded5c05cb67aeb6e8d52a2a4b469fe06807fc3b`. De novo only; 25,000 extreme high vs 25,000 extreme low in both directions, top_n=60, k=5..8, fast, background correction; 32 accepted PWMs. A separate exploratory bank adds 18 PWMs discovered from training-only 1–3-mer ridge residuals, including redundant seeds; 50 total. No database priors. Absolute high/low sampling is not optimized for independent residual mechanisms.

Recovered earlier `benchmarks/real_data/pfm_cnn/models.py` on `pfm-cnn-hybrid`; train one positive stringency alpha per motif (also fixed alpha=1 and one global shared alpha controls). Effective column before leash: softmax(alpha * log p0). Exact both-strand maximum log-odds over valid sites, with uniform background. Use expm1(clip(score,0,5)) as in the original exponential activation. Linear readout plus 4 mono counts; optional 1–3-mer counts in exploratory residual bank run. Standardize features on training only. This is strand-invariant, not positional/interaction-aware; no free CNN filters. The fixed-bank max can be cached because a positive exponent preserves the ordering of sites.

For the 10% leash, an explicit residual probability shape q = softmax(log p_alpha + delta) is projected towards p_alpha so 0.5 * sum_b |p_effective - p_alpha| <= 0.1 for **every column**, including during training and evaluation. Therefore at most 10 percentage points total probability mass moves per column *beyond the stringency change*. Padding is frozen. Alpha itself can alter the original motif more than 10%, intentionally; we did not find old exact leash code. The shape leash is not a +/-10% relative elementwise restriction. Exact scan uses argmax from detached convolutions and differentiates the winning site; piecewise exact for max pooling. Test verifies cached alpha vs direct convolution, exact best-site score, finite gradients, neutral padding, and TV bound. Leash starts from the best alpha-only checkpoint.

### Reproduction

Python 3.12, numpy 2.3.5, scipy 1.17, sklearn 1.8, torch 2.16 CPU, pyarrow, and pinned motifscan. Hardware 9 CPU cores. From this directory:

```bash
python dream_scale_data.py --train train-00000-of-00002.parquet train-00001-of-00002.parquet --test test-00000-of-00001.parquet --out scaled.npz --n 340000
python dream_scale_discover.py scaled.npz --n 300000 --cap 25000 --top 60 --threads 4 --out dream_bank.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python dream_scale.py scaled.npz --bank dream_bank.json --out dream_scale_results.json --epochs 5 --leash-epochs 2 --batch 2048 --threads 6
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python dream_scale.py scaled.npz --bank dream_bank.json --out dream_scale_baseline.json --baseline 1 3 5 --baseline-only --threads 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python dream_residual_discover.py scaled.npz --raw-bank dream_bank.json --out dream_residual_bank.json --threads 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python dream_scale.py scaled.npz --bank dream_residual_bank.json --out dream_scale_residual.json --epochs 5 --batch 2048 --threads 3 --background-k 3 --modes fixed per_motif_alpha
python test_dream_scale.py
python dream_export.py dream_scale_results_per_motif_alpha_leash.pt dream_leashed_model.json
```

The test is a numerical verification, not independent replicate performance. Use `--n 1040000` and `--ntrain 1000000` throughout for a larger run, and increase leash epoch budget; do not tune hyperparameters using the existing test. GPU via `--device cuda` or `--device mps` (CPU tested only, not GPU). For the full 6m training set modify data materialization and train in streaming batches rather than using fixed random sample allocation.

### Results

| Model | Trainable values (nominal) | Val MSE | Random Pearson r² | Designed Pearson r² |
|---|---:|---:|---:|---:|
| 1 mer ridge | 4 + bias | 4.7994 | .1374 | .0697 |
| 1–3 mer ridge | 84 + bias | 3.5961 | .3544 | .4384 |
| 1–5 mer ridge | 1364 + bias | 3.2832 | .4113 | .5435 |
| 32 fixed PFM + mono | 37 | 4.2646 | .2370 | .3295 |
| 32 PFM, shared alpha | 38 | 4.2451 | .2389 | .3478 |
| 32 PFM, one alpha each | 69 | 4.2321 | .2422 | .3565 |
| 32 PFM, alpha + 10% leash | 2245 | 3.9699 | .2888 | .4517 |
| 50 raw+residual PFM fixed + 1–3 mer | 135 | 3.5103 | .3702 | .5038 |
| 50 raw+residual PFM alpha + 1–3 mer | 185 | 3.4395 | .3822 | .5840 |

The 32-motif leashed model has 335 active columns (3 independent shape degrees per column = 1005, plus 69 readout/stringency values; nominal allocated tensor includes inactive padding and softmax redundancy). The mean column TV was .02823, max .08971, so the leash predictions improve without requiring the full allowed distortion. Val MSE continued falling at epoch 2: not converged. Shared alpha alone improved modestly; per-motif alphas slightly more. Initial catalogue is weaker than all k-mers and consists largely of correlated/composite motifs. Residual bank plus short k-mers improves the designed Pearson r² over 1–5-mers, though the random r² is lower. This is evidence of complementary predictive information, not of a statistically significant leaderboard improvement or proof that the residual motifs alone outperform 1–5-mers. The residual model changes both catalogue and background; ablate each next. The stronger designed-test result is measured on all designed sequences, not individual task subsets.

Next: continue optimizing leashed residual bank from alpha-only checkpoint, try positional/multi-site pooling, test replication-supported residual feature discovery and duplicate merging; run on 1M train and the official scoring protocol with disjoint subset evaluation. Current exploration is still a 300k training sample, less than 5% of the 6.1m training shard.

### Follow-up: leash on the richer residual catalogue

Starting from the selected 50-motif per-alpha + 1–3-mer checkpoint, fit the same TV-bounded shape residuals for two epochs:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python dream_scale.py scaled.npz --bank dream_residual_bank.json --out dream_scale_residual_leash.json --leash-epochs 2 --batch 2048 --threads 6 --background-k 3 --modes per_motif_alpha_leash --init-checkpoint dream_scale_residual_per_motif_alpha.pt
python dream_export.py dream_scale_residual_leash_per_motif_alpha_leash.pt dream_residual_leashed_model.json
```

Validation MSE 3.43953 -> 3.40046 -> 3.37711. Random test Pearson r² **.39457** (variance R² .39432, Spearman .65258); designed Pearson r² **.59916** (Spearman .79536). Mean TV .014676, max TV .069231. Nominal parameters 3585 (active columns 498, 3 shape degrees per column, plus 185 output/stringency values = up to 1679 degrees before feature redundancies). Two epochs, 198 seconds on CPU; val still improving. The stronger catalogue leashed model gains 0.0152 designed r² over the same catalogue without leash, 0.0557 over 1–5-mer ridge on designed sequences, but remains 0.0168 behind the ridge on random sequences. No official composite score. One split, exploratory analysis with repeated read-only test assessments; use untouched data to confirm.

Important: fixed and leashed PWM pooling is strand-invariant, while the short-k-mer background is orientation-specific. A strand-aware/position-aware PWM layer could improve prediction without changing the motif catalogue. Explicitly test this along with count/multiple-site pooling before increasing free neural-network capacity.
