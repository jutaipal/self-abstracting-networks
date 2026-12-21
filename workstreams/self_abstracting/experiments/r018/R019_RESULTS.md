# R019 · Orthogonalising predictions across abstraction levels

21 December 2026 · [Protocol and mathematics](R019_PROTOCOL.md) · [Model](predictive.py) · [Raw evaluations](r019_pilot/raw.tsv) · [Paired estimates](r019_pilot/summary.tsv)

**Keep the reversible transform. Leave the extra filter off by default.** On 16 fresh synthetic seeds, re-expressing the predictions preserved them to roundoff. Filtering beat diagonal shrinkage on mean excess MSE but slightly worsened all three signal cases relative to the unmodified R018b fit.

## Using the layer

Stack additive predictions from any levels into columns of the same observation-by-output layout. Recompute the frame when the training predictions change. For validation and inference reuse the training frame. With PyTorch float64 tensors use

```python
import torch
from predictive import fit

frame = fit(P_train, w=fisher_diagonal, xp=torch)
parts = frame.contributions(P_train)
prediction = parts.sum(dim=1)
held_out_parts = frame.contributions(P_test)
original = frame.restore(frame.basis(P_train))
```

Use the default zero ridge for independent columns and a positive ridge for near-duplicates or more columns than rows. At zero ridge the parts are mutually Fisher-orthogonal on the fitting data. Positive ridge gives exact orthogonality in an augmented space only. The first-order PyTorch backward uses the square-root derivative, including at repeated positive eigenvalues. No second-order autograd support. The basis can mix named effects, so attribution and independent confirmation use restored named coordinates. P can include a general prediction, local deviations and interactions together. The layer assumes additive contributions on a common scale, such as logits before a nonlinear link.

## Pilot

Each entry is mean weak confirmations out of four followed by independent excess MSE. All variants used the same fitted dictionary, discovery-only metric and original confirmation rule. The general contribution and 64 named residual predictions were stacked across 12 outputs. The exact reconstruction control used the original named scores for testing, since the basis transformation leaves them unchanged.

| Scenario | R018b | Diagonal shrinkage | Full filter |
|---|---:|---:|---:|
| Shared | 1.000 / .02596 | .938 / .02658 | .938 / .02642 |
| Competing | .938 / .02286 | .938 / .02313 | 1.000 / .02295 |
| Unrelated | .125 / .04000 | .125 / .04108 | .125 / .04104 |

One additional weak interaction was confirmed across the 16 competing runs and one fewer across the shared runs. Rare recovery was unchanged. Under pure noise all variants had a false call in 1/16 runs and under whole-response permutations 0/16. Filtering reduced pure-noise risk from .00567 to .00492. The full filter can reverse the signs of named contributions even though all spectral gains are nonnegative. In the competing scenario an average of 7.75 of 64 named weights were negative. No consistent discovery gain or empirical evidence of learning additional mechanisms.

Maximum held-out reconstruction error was 5.33e−15. With ridge 1e−8 the largest entrywise defect from orthonormality in prediction space was .00894, versus 5.27e−10 or less after augmentation. A fully redundant feature cannot supply an independent direction. Orthogonal coordinates alone do not add evidence. A training objective depending only on their sum has the same gradient as the original predictor. Any learning advantage requires an operation that uses the individual coordinates.

## Reproduction

From this directory with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and PyTorch 2.6.0 CPU for gradcheck, run

```bash
nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash -ec '
  python -W error -m unittest -v test_predictive
  python check_torch.py
  python -W error r019.py replay_r019
  cmp r019_pilot/raw.tsv replay_r019/raw.tsv
  cmp r019_pilot/summary.tsv replay_r019/summary.tsv
' > r019.log 2>&1 &
```

[Four tests](test_predictive.py) and the R018b PyTorch gradcheck passed. The 320-row raw table and summary replayed byte for byte here. The [runner](r019.py) checkpoints the raw table after each seed. Same-condition seeds are paired across models, and conditions reuse seeds. No biological samples or changes to the R018 workstation runner.
