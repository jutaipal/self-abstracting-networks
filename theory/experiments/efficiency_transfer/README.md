# Efficiency and transfer results

The predeclared PROTOCOL.md was committed before execution (8649f8f).
simulate.js committed a94f150; exact benchmark function executed in the
tool runtime; standalone Node wrapper not independently rerun.
48 independent seeds, three target regimes with shared random designs,
seven target sample sizes; 1008 paired condition/seed/sample rows.
Source sufficient-statistic observations and target raw Gaussian data
are synthetic. All per-seed risks, lost energies, summaries and executed
MAC counts saved in Git.

## Target transfer

First tested number of new target observations attaining mean excess
risk <=.5, predeclared (not interpolated; >256 means not attained):

| Model | Shared only | Private energy .5 | Private energy 4 |
|---|---:|---:|---:|
| Frozen recursive anchor bank | >256 | >256 | >256 |
| Reconstructed rank-4 / conventional PCA | 32 | >256 | >256 |
| Oracle true span | 16 | >256 | >256 |
| Target-only isotropic ridge (oracle total prior variance) | 128 | 128 | 128 |
| Reconstructed + fixed private shrinkage | 32 | 64 | 256 |
| Conventional full source-covariance prior | 32 | 64 | 256 |
| Reconstructed + oracle private variance | 32 | 64 | 128 |

For shared targets the mean lost squared signal energy is .7163 for
the frozen anchor span and .1434 for reconstructed PCA. At 32 examples,
risk .9248 vs .2972, versus 1.4655 for target-only ridge. Reconstruction
has 67.9% lower risk than the rank-matched frozen bank and needs one
quarter of target-only ridge's sample count on the tested grid.
Conventional PCA is precisely the same algorithm here, not a separate
inferior baseline. The full source covariance comparator also reaches
the target at 32. At 256 target-only ridge .1378 beats fixed rank-four
PCA .1587: bias persists after variance falls. The source bank has
48 noisy observations of full coefficient vectors; this source cost
is not matched to a target-only learner or counted as raw example
pretraining. Known target rank, Gaussian noise and prior variances
are favorable. Target-only ridge is granted true total prior variance;
the oracle-private comparator is given true private energy. Neither is
a universal optimally tuned baseline. No direct human comparison.

At private energy .5, fixed rank-four learners cannot reach the
threshold. The hybrid and source covariance priors attain it with 64
examples versus 128 for target-only. At private energy 4, target-only
attains it with 128 whereas fixed hybrid/covariance need 256. Thus
transfer can hurt; private adaptation must not be suppressed. Actual
mechanism identities not identified, just a subspace. This is a single
source reconstruction ablation, not repeated nonlinear graph revision.
No held-out motif compositions, tissue-specific expression, IID neural
baseline, or matched source training cost. A positive result supports
reuse, not a distinctive advantage over ordinary transfer learning.

## Actual execution

Explicit loops executed both dense and shared inference for the same
matrix B=UA. MAC counts per input all outputs: 1536->320, 16384->2560,
131072->18432, with max output discrepancy <6e-13. Factorization also
reduces retained weight storage by the same ratios, but introduces a
temporary intermediate. For one uncached output, materialized dense
is cheaper. No full-system memory or training cost measurement.

Additional real CPU microbenchmark timing.py, executed locally
with NumPy 2.3.5, OpenBLAS 0.3.30 SkylakeX, one BLAS thread, x86_64,
float64, seed 27117. Nine alternating timing blocks, warmup, medians,
outputs and temporary allocations included; factors and dense
weights precomputed. Source differs from local executed script only
in portable output path. Rounded timing.tsv retained; raw timing.json
available as conversation attachment. CPU model not identified,
single environment, timing variance, not a reproducible universal
speed claim. Not a sparse-kernel or neural-pruning benchmark.

Largest 1024x128 rank16 example: stored weights 1 MiB vs 144 KiB,
per-input 131072 vs 18432 MACs (7.11x), batch64 measured latency
628.13 vs 109.85 microseconds (5.72x speedup); batch1024 4.77x.
Smallest batch1 example despite 4.8x fewer MACs is 1.69x slower
because two operations introduce overhead. This is standard exact
low-rank execution, not a novel compression algorithm.

Next decisive test: transfer a discovered and repeatedly revised
motif/interaction language to held-out combinations of TF availability.
Use same source data, discovery and target fit, disable only
revision/abstraction in ablation; include learned low-rank, multitask,
pruned/distilled models; measure error versus actual compute and target
sample counts. This experiment alone does not test nonlinear
compositional generalization.
