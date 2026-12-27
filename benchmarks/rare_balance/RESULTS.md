# Protected residual direction: follow-up (2026-12-27)

Fresh paired seeds 19350–19361, same sample sizes and four scenarios as PILOT_RESULTS.md, centered label permutation, exactly replayed first seed in all scenarios excluding timing. Rank assertions passed on each model. All seven methods use the same fit rows. Native and independent natural-calibration results are preserved in reserve/.

Masked mechanism, means across twelve seeds:

| Method | Native clean test MSE | Calibrated MSE | Rare recovered (/6) | Native rare coefficient MSE | Native fit seconds |
|---|---:|---:|---:|---:|---:|
| Ordinary rank 3 | .51954 | .51814 | 0 | 8.24701 | .021 |
| Ordinary rank 4 | .04013 | .03939 | 6 | .03078 | .014 |
| Weighted rank 4 | .04874 | .04768 | 6 | .02943 | .031 |
| Rank 3 + uniform residual 1 | .04012 | .03939 | 6 | .03064 | .028 |
| Rank 3 + weighted residual 1 | .04207 | .04117 | 6 | .02822 | .032 |
| Rank 3 + random-weight residual 1 | .04218 | .04124 | 6 | .03454 | .034 |
| Full ridge | .07205 | .15945 | 6 | .05385 | .020 |

Uniform residual reserve approximately reproduces direct rank four; neither weighted model demonstrates a recovery advantage. Native rare coefficient MSE is slightly lower for weighted reserve but its clean predictive MSE is higher; calibrated rare coefficient MSE .05017 vs ordinary rank four .04845. Paired differences and standard errors in summary.tsv. Shared-direction and partial-null scenarios favour the simpler rank-three model (native .0315/.0313 compared with rank-four .0425/.0422). Thus forcing extra capacity is not free. With permuted labels, rank-four average false responses at coefficient norm >=1 were 93.08 native and 2.83 calibrated; weighted reserve 94.08 and 2.17, respectively. These are effect-size diagnostics, not calibrated significance tests. Full-ridge head refit is particularly poor under permutation (116.5 false responses). Calibration cannot be presumed to remove all overfit.

## Mathematical interpretation

For centered design X, nonnegative diagonal W and ridge lambda, the optimal rank-k ridge regression minimizes ||W^(1/2)(Y-XB)||_F^2 + lambda||B||_F^2 with rank(B)<=k. Let G=X^T W X+lambda I and H=X^T W Y. Completing the square gives a best rank-k approximation of G^(-1/2)H; multiplying by G^(-1/2) recovers B. Equivalently project G^(-1)H onto the top k right singular directions of G^(-1/2)H. The pilot uses this solution in standardized coordinates. Uniform residual addition is closely related to retaining another singular direction, though the ridge penalty and stage-specific intercepts mean exact equivalence is not asserted. This is why ordinary rank matching is essential.

Natural readout calibration can only reweight directions inside the learned basis. In a well-specified population linear model, strictly positive sampling weights depending only on X do not change the unrestricted conditional mean; finite noisy samples, shrinkage, misspecification and representation constraints change the result. Upweighting is an optimization/estimation intervention, not new information. ESS is a weight concentration diagnostic, not independent sample count.

## Next discriminating experiment

Do not launch a large weighting sweep on these results. The additive toy has known indicator features and closed-form optimization, precisely where the optimizer does not need help reaching a representation. The actual hypothesis concerns de novo nonlinear filters that fail to acquire rare features under the same capacity. Pending: small PWM500 sequence pilot comparing ordinary end-to-end, extra capacity, independent feature-first extraction or teacher, fixed exposure, adaptive exposure with matched steps, and natural readout recalibration. Separate overlapping sequence clusters before assigning fit/discovery/calibration/test, supervise candidate nomination only on fit/discovery, preserve full label permutations, and test epistatic pairs whose constituents have no marginal effects, correlated decoys and nulls. Keep discovery and prediction permissions distinct; learn a smooth full-capacity residual gate only if held-out evidence supports it. No claims about simultaneous extraction, neural optimization, statistical significance or differentiable graph merge/fragment from these toy runs. Environment lacks PyTorch and pinned motif catalogue; sequence track deferred, not falsified. Expensive run not justified yet.

Reproduce from benchmarks/rare_balance:
```bash
nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -W error reserve.py --out replay-reserve > replay-reserve.log 2>&1 &
```
