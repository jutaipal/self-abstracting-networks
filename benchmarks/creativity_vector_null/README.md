# Does the three-vector decomposition reject noise?

Diagnostic for [ThreeCreativityVectors](../../san/visionary/creativity_vectors.py) at `a40cd62683b5614875c12f55d5dce2ea0b33ed9d`. The [replay script](check_noise.py) and [seed-level results](cases.csv) were committed in `6cfe7c249491b14ca19016040ffae25b408623f9`. See [BUG-007-VIS](../../BUGS.md#bug-007-vis--labelled-noise-can-acquire-a-visionary-component). The original implementation is unchanged.

## Test

If a positive visionary rank indicates structure beyond ordinary and associative variations, it should be rare on independent Gaussian noise with arbitrary labels. Each row below uses seeds 0–99 and both label settings on the same matrices. The outcome is whether the fitted visionary subspace has positive dimension. These are counts of positive fits, not tests of individual compositions.

| Input | Rows × features | No labels | Supplied labels | Labelled fits using fallback | Mean labelled visionary share |
| --- | --- | ---: | ---: | ---: | ---: |
| Independent standard normal | 64 × 5 | 1/100 | 100/100 | 100/100 | 14.17% |
| Independent standard normal | 220 × 40 | 0/100 | 100/100 | 0/100 | 11.55% |
| Two centroid shifts plus independent noise | 64 × 5 | 11/100 | 100/100 | 100/100 | 14.11% |

Supplied labels cycle through two or five groups respectively. The third condition shifts the first column by −8 or +8 according to the true group. This leaves no additional population structure within groups. Two runs produced byte-identical CSV files. The four shares summed to one within 1e−9 in all fits.

## Interpretation

The variance identity checks the geometry. The component names require independent validation. The code first fits the centroid span and then uses a preset number of ordinary directions. Subtracting the centroid span from centred observations also removes the group means. Thus, apart from numerical degeneracies, the residual singular directions come from the same projected within-group spectrum as the ordinary directions. The choice of rank can move an axis between the two categories.

For supplied labels the global Holm check is skipped. With one residual dimension at n = 64 and eigenvalue λ > 0.05, the threshold is 0.85 × (1 + 1/8)² × λ > λ. The fallback then selects that axis. For the 40-feature case the relaxed threshold alone selected directions, so removing only the fallback would be insufficient. The unlabelled Holm check tests the input globally, leaving a separate question about the residual.

The [earlier historical study](https://github.com/jutaipal/self-abstracting-networks/blob/4be1b1e82de6367ce672ba4d8928f97b3980459c/visionary_creativity/results/stage2_retrodiction_exhaustion/stage2_retrodiction_and_era_exhaustion.json) used different operators. Its combined direction had positive cosine alignment on three music comparisons but worse future log loss than the unchanged baseline in all three. This diagnostic uses no music data and cannot establish the predictive value or prevalence of any kind of creativity.

A relevant follow-up would freeze all transformations before each historical cutoff. Test whether early deviations anticipate later adoption by independent artists after accounting for distance, genre, popularity, artist, temporal trends and recording technology. Compare with residual principal components, rank variation and matched random directions. Include style-preserving nulls and check that the result survives an untouched period.

## Reproduction

Python 3.12.16, NumPy 2.3.5, one BLAS thread. The diagnostic used isolated copies of the two source modules to avoid loading unrelated package initializers. From the repository root run

```bash
nohup bash -eu -o pipefail <<'REPLAY' >creativity-null.log 2>&1
work=$(mktemp -d)
mkdir -p "$work/san/hasa" "$work/san/visionary"
cp san/hasa/topology.py "$work/san/hasa/"
cp san/visionary/creativity_vectors.py "$work/san/visionary/"
cp benchmarks/creativity_vector_null/check_noise.py "$work/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$work/check_noise.py" > "$work/replay.csv"
cmp benchmarks/creativity_vector_null/cases.csv "$work/replay.csv"
REPLAY
```

Different numerical libraries may change the last digits. Check the rank and gate columns separately if the byte comparison fails.
