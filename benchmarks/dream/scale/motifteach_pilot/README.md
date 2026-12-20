# DREAM: motifteach and channel contribution orthogonality

20 December 2026. [Protocol](PROTOCOL.md), frozen checkpoints and training
trace committed before inspection of holdout scores (77d635016564).
One small feasibility run; one seed, 4,096 training rows and two epochs.
50 known PWMs and 14 free channels; forward/reverse shared kernels.
All teaching comparisons start from the same PWM-initialized checkpoint.

| Model | Confirm MSE ↓ | Confirm r² ↑ | SNV r² ↑ | RMS contribution cosine ↓ | Active channels |
|---|---:|---:|---:|---:|---:|
| Random initialisation | 4.913241 | .141360 | .037919 | .583743 | 41 |
| PWM initialisation | 4.895718 | .149127 | .044026 | .516325 | 47 |
| PWM + teach | 4.928389 | .141127 | .046222 | .511790 | 44 |
| PWM + orthogonality | 4.963251 | .144988 | .044920 | .235792 | 41 |
| PWM + teach + orthogonality | 4.965138 | .137902 | .046127 | .236770 | 41 |

The existing motifteach penalty makes attribution profiles more
motif-like but **does not improve sequence-level prediction here**.
Teach vs PWM increases MSE by 0.03267 (nominal conditional paired 95%
interval 0.01626 to 0.04909). Orthogonality alone and the combined
model also increase MSE. The SNV r² differences are small, with
direction accuracy 56.15%, 56.30%, 56.05%, 56.00% for the PWM, teach,
orth and combined arms respectively (2,000 sampled private pairs);
not an official leaderboard score. No robust improvement in variant
direction has been demonstrated.

The direct contribution-orthogonality objective does work in its
intended narrow sense: combination reduces confirm RMS cosine
54.1%, from 0.5163 to 0.2368, but also reduces active channels from
47 to 41. This penalty is not evidence of recovering independent
causal mechanisms. With orthogonality alone, aggregate contribution
SD drops from .8563 to .5939 despite similar mean per-channel SD.
Mean centered anchor cosine is .991 for PWM, .992 teach, .983 orth,
.984 combined. All initialized channels still have their own
original anchor as the nearest (unaligned, forward orientation)
catalogue matrix. Catalogue motifs can overlap.

## Gate specificity

On 64 original validation sequences, match rates for the unmodified
profile correlation gate using circularly shifted attributions:

| Catalogue | Correlation threshold | Actual, PWM-only | Shifted, PWM-only |
|---|---:|---:|---:|
| 5 motifs, 10 orientations | .6 | 98.02% | 3.66% |
| 50 motifs, 100 orientations | .6 | 99.66% | 29.69% |
| 50 motifs, 100 orientations | .8 | 54.08% | 0.98% |
| 50 motifs, 100 orientations | .9 | 2.34% | 0.10% |

At .8 with all motifs, teaching increases actual match rate to 77.10%
and shifted rate is .44%. Thus shape teaching changes the criterion
it optimizes while test MSE worsens. Shifted profiles retain local
structure; the hit rates are not estimates of actual motif-site FDR
because windows and motifs are dependent and shifted profiles differ
from the real background. The 5-motif set is the first five, not
a random sample. This is a warning about correlation-gate multiplicity,
not a claim every actual match is spurious. All models have empirical
two-sided heldout Pearson p=.005 (199 permutations); this tells us
predictions contain sequence signal, not that the teacher is causal.

## Next step

Instead of indiscriminate winner-per-window matching or full activation
decorrelation, gate on strong **sequence** evidence plus a signed,
conditional attribution/feature-intervention match; calibrate using
dependent nulls and size of the motif catalogue. A high attribution
similarity alone is not binding evidence. Test threshold .8 as a
preliminary candidate, not a general cutoff. Preserve overlapping
family motifs where supported; apply orthogonality to unique
out-of-sample predictive increments (conditional on related motifs)
rather than force biologically correlated signals apart. Require a
non-collapse check and matched, fully converged multiple-seed CNNs.
Test null retraining with training-only motif discovery, independent
assay or homology-group splits, and synthetic correlated versus
truly independent features. The current single-seed shallow CNN
has not converged and its catalogue uses the 300k training pool.
No claim that this pilot generalizes to fully trained deep CNNs.

All numeric results in [scores.tsv](scores.tsv), [paired.tsv](paired.tsv),
[gate_diagnostics.tsv](gate_diagnostics.tsv), and [train.jsonl](train.jsonl).
Native C++ predictions matched PyTorch on 1024 validation sequences
(max absolute error 1.21e-7) including exact contribution checks.
No changes made in motifteach itself.
