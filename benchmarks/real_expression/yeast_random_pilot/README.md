# First measured sequence-to-expression pilot: random yeast promoters

17 December 2026. Protocol committed before execution c56f3d4;
source 5265413. All three predeclared splits completed. The exact
committed JavaScript experiment function executed in the tool runtime
with the public GitHub data file; the standalone Node wrapper was not
separately rerun. A multi-seed tool call timed out after archiving
27102; 27103 was rerun separately and all three archived files were
read to calculate summary.tsv. Reproduce: download the pinned source
data file and run node experiment.js Random_testdata_complex_media.txt
27101 (also 27102,27103).

Data source: Vaishnav et al., Nature 2022,
https://doi.org/10.1038/s41586-022-04506-6
https://github.com/1edv/evolution/blob/master/app/Random_testdata_complex_media.txt
verified Git blob 56bc003786e8b9c8a7789ebccfe2caf9c2e514b3.
[Pinned exact source file](https://github.com/1edv/evolution/blob/bf4a41983a82ac81b3ef60fa33fc0e253760c73d/app/Random_testdata_complex_media.txt).
The upstream repository declares MIT (see [original notice](UPSTREAM_EVOLUTION_LICENSE.txt)); a separate data-specific licence was not identified. Raw input is linked rather than bundled. Result JSON files contain a subset of measured labels and prediction indices, alongside our generated model outputs. Cite Vaishnav et al. (2022); the upstream notice does not license the self-abstracting-networks project.
3331 unique full sequence/expression records; one lacked the specified
exact suffix; 3330 retained after trimming 14-base prefix and 13-base
suffix. Variable insert length retained, not fixed N80. Expression
labels as supplied, no normalization or published predictions. For
each deterministic shuffle: D=1800, C=500, V=400, T=630. Splits
overlap, so not three independent biological replications. This is
a small within-library resplit of an authors' test resource, NOT their
original training set or their official evaluation. All candidate
selection and ridge tuning kept separate from T.

## Results

Mean across the three splits. Test R² uses the respective test mean;
Pearson r is correlation, not squared correlation.

| Method | Test MSE | R² | Pearson r | Total columns |
|---|---:|---:|---:|---:|
| Length + oriented 3-mer counts | 6.55626 | .61057 | .78296 | 65 |
| Recursive exact 6-mer bank | **6.44228** | **.61778** | **.79066** | 129 |
| Recursive selectively pooled 6-mers | 6.79423 | .59759 | .78246 | 129 |
| Pooled + boundary correction | 6.82253 | .59605 | .78190 | 133.67 |
| All supported canonical 6-mers | 6.70806 | .60221 | .78000 | 2145 |

Mean training-mean predictor test MSE 16.98556. All methods include
the same 65 short/length features and fit jointly. Ridge alpha chosen
from 1,5,20,80 on V; all6 chooses 80 in every split (upper grid edge,
so a wider validation-only grid is a necessary strong-baseline check
before claiming superiority). Exact64 improves mean MSE by 4.0%
relative to all6 (wins all three), and 1.7% relative to short (wins
two of three). Exact uses 129 vs 2145 columns, a 16.6-fold reduction
in input-to-linear-head columns, NOT an executed speed or memory
measurement. Feature extraction may still scan all words. Pooling
is worse than exact in all three splits (5.5% worse mean MSE);
boundary correction is also worse than exact in all three.
Boundary corrections accepted 6,2,6; in split 27102 they improve
the pooled baseline, but not the exact baseline. Final held-out
predictions, labels, indices, bank and edit traces saved for each
split. No tuning on T.

## Interpretation and next experiment

This is real quantitative reporter expression, unlike synthetic
truth and active-versus-shuffled sequence classification. The
small positive result supports recursive exact-word selection
as a compact baseline in this limited-data regime. It does NOT
support a claim that the tested pooling or revision improves
real expression prediction. No PWM/affinity model, long-range
grammar, TF-availability vectors, strong neural baseline or
OOD test. No inference of individual biological mechanisms.
Sequences and activity are from a single yeast medium; not
human tissue-specific endogenous expression. No matched training
compute or executed inference benchmark. Random splits not grouped
by near-identical sequence families; future designed/mutational
sets need group-aware splitting.

Next: expand to the Random Promoter DREAM Challenge data
(https://zenodo.org/records/10633252, GSE254493), train at fixed
sample budgets with separate designed tests and a well-tuned
k-mer ridge and compact CNN/LegNet control, include oriented
motif affinity and positional effects. Preserve the exact recursive
bank as revision-off control. Test whether learning corrections
from jointly fitted affinity/residual coefficients and independently
evaluating actual predictive gains helps, rather than extending
the candidate language indiscriminately. For human regulatory
transfer, use quantitative Sahu GP5d/HepG2 STARR-seq reporter
measurements (GSE180151/3/7), preferably known motif interventions
or matched promoter-enhancer and cell-line measurements, not
binary active/shuffled labels. These larger/biological follow-ups
are not yet executed.
