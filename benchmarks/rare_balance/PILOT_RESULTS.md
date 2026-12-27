# Rare-exposure balancing: first pilot (2026-12-27)

Hypothesis: residual nominations on independent observations can guide bounded inverse-frequency exposure weighting, and a natural-distribution head refit can recover predictive calibration. See PROTOCOL.md. This is an indicator-level matrix experiment, not a neural sequence experiment.

Twelve paired seeds (19300–19311), four scenarios; 2048 fit rows, two disjoint 512-row nomination panels, 1024 calibration rows, 4096 untouched test rows. Fitted reduced-rank ridge is an analytic optimum of the weighted ridge objective in standardized coordinates, not an undertrained gradient baseline. Candidate features are low-frequency columns (at least two observations in fit). Score is norm of residual cross-product divided by centered indicator norm; two panels select disjoint lists of eight candidates. Static nominations use the original baseline, adaptive nominations use an intermediate reweighted fit. Max-over-present weights are capped at 8 with square-root inverse-frequency scaling. The oracle uses true rare identities. The all-rows comparator spends discovery and calibration observations in fitting. Timing excludes dataset generation.

Masked rare coefficients lie along a fourth independent response direction, while the rank-three model is constrained to choose only three directions.

| Native method | Clean test MSE | Rare recovered (/6) | Rare coefficient MSE | Rare nominated | ESS |
|---|---:|---:|---:|---:|---:|
| Rank three | .52090 | 0 | 8.2465 | 0 | 2048 |
| Static | .55674 | 0 | 8.2004 | 6 | 1547 |
| Adaptive | .55563 | 0 | 8.2036 | 6 | 1547 |
| Oracle | .57734 | 0 | 8.1528 | 6 | 1702 |
| Frequency-matched random | .53333 | 0 | 8.2439 | 1.75 | 1551 |
| Full ridge | .07089 | 6 | .0512 | 0 | 2048 |
| Rank three, all rows | .50639 | 0 | 8.2380 | 0 | 4096 |

After natural head calibration, static/adaptive/oracle MSE .529/.529/.530 versus baseline .521; still zero recovered. In the shared-direction case ordinary rank three already recovers all six (native .031 clean MSE, calibrated .029). No improvement from reweighting. Whole-label permutation generates many spurious coefficient responses (native baseline 91.67, static 94.92, adaptive 96.33; calibrated 1.17, .83, 1.08 at norm threshold 1). First permutation's clean-risk statistic includes an irrelevant intercept from the uncentered shuffled labels; coefficient statistics are unaffected. Full-ridge calibration with only 1024 rows and very weak head shrinkage increases false responses; this is not a universally beneficial calibration procedure. No empirical FDR claim follows from the effect-size threshold.

Stage of loss: discovery successfully nominates the six rare effects, but model capacity/truncation prevents their route into predictions. More exposure to the same examples is not additional independent evidence. Weighting can change the subspace selected but cannot create a fourth dimension; calibration only refits within the selected subspace.

Follow-up motivated by this negative result: compare ordinary rank four with a protected fourth residual direction on fresh seeds, at equal rank. Not a proof that weighting cannot help practical nonlinear learning. Neither actual parallel feature extraction nor emergent sequence features, epistasis or correlated decoys tested. PWM500 pending because PyTorch and pinned JASPAR catalogue unavailable in this environment. No new Sahu panel computation.

Reproduce from benchmarks/rare_balance:
```bash
nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -W error pilot.py --out replay-pilot > replay-pilot.log 2>&1 &
```
Raw and aggregate outputs in pilot/; raw parameter file records NumPy version.
