# PT006 and PT007 | How much of a task difference should survive?

The best default in these synthetic trials was to keep the original PT005 choice unless both rankings favoured partial sharing in a separate check. With mixed tasks it improved average precision (AP) and positive dense-rank correlation on average. With conflicting objectives it avoided a large correlation loss. It cannot guarantee protection for every task or seed.

## What changed

The trainer, inputs, early stopping, held-out test blocks and equally mixed score are unchanged. One shared network with five heads is trained per trial. PT005 selects a rank from 0, 1, 2 and 4 using calibration AP/2 + (1 + correlation)/4. A rank keeps a prefix of the four directions of variation among heads. We instead allow each direction to be retained fractionally.

Let the rank-zero output be B and the change from prefix k−1 to k be Dₖ on the same inputs. Prefix 4 reproduces the unrestricted network. Write

$$
O(w)=B+\sum_{k=1}^4 w_k D_k,\qquad 0\le w_k\le 1.
$$

This preserves the mean head. We fit four numbers with the same loss as training, on separate calibration blocks. That loss is mean binary cross entropy plus half the mean squared error on standardised log amounts among positives. A scalar baseline ties all weights. A second hard baseline selects the same discrete ranks by loss. Fitting continuous weights need not save any inference parameters. The intended gain is predictive accuracy.

## Two mathematical checks

For a fixed direction with true effect X, error E, and E[X E] = 0, set S = E[X²] and N = E[E²]. Assuming S + N > 0, the risk is

$$
R(w)=(1-w)^2S+w^2N=\frac{SN}{S+N}+(S+N)\left(w-\frac S{S+N}\right)^2.
$$

A weight estimated independently of the evaluated effect and error improves on the best binary decision exactly when its mean squared error around the optimal weight is below min(S,N)²/(S+N)². This follows by comparing with min(S,N). Near a purely shared or purely private direction, small errors in an estimated weight can erase the advantage. This identity assumes squared error and a fixed direction. It does not imply that ranking improves for trained directions.

The actual calibration problem has a separate guarantee. For row i write aᵢ and bᵢ for the four increments of event and amount predictions, pᵢ for predicted probability and mᵢ for the event indicator. For M rows and P positive rows, the Hessian is

$$
\nabla^2 L=\frac{1}{M}\sum_i p_i(1-p_i)a_i a_i^T+
\frac{1}{P}\sum_i m_i b_i b_i^T \succeq 0.
$$

Both scalar and hard choices are feasible, so the optimum cannot have higher calibration loss. All 480 PT006 fits satisfied this numerical check within 1e-8. Neither test loss nor ranking inherits that ordering.

## PT006 | Exploration

Each cell has 48 paired seeds, 73001–73048, with 2,048 training rows per task unless indicated. Calibration uses either 2,048 rows per task or its first 128 rows (four whole blocks). The test has 4,096 rows per task. Positive correlation is Pearson correlation of dense ranks among positive rows. Values are mean changes from PT005 adaptive rank at equal mixing. Higher AP and correlation are better.

| Condition | Calibration rows | Δ AP | Δ correlation | Both up |
|---|---:|---:|---:|---:|
| Mixed | 2,048 | +0.00196 | +0.00294 | 32/48 |
| Mixed | 128 | −0.00050 | +0.00020 | 18/48 |
| Mixed, 8,192 training rows | 2,048 | +0.00049 | +0.00065 | 23/48 |
| Shared | 2,048 | −0.00011 | −0.00013 | 4/48 |
| Unrelated heads | 2,048 | −0.00168 | −0.00148 | 3/48 |
| Conflicting objectives | 2,048 | +0.01874 | −0.03989 | 2/48 |

For mixed tasks with 2,048 training and calibration rows, the mean fitted weights were 0.931, 0.516, 0.271 and 0.228. Relative to scalar shrinkage the four weights gained 0.00374 AP and 0.00530 correlation. Relative to discrete rank chosen by the same loss they gained 0.00247 and 0.00336. That comparison isolates continuous weighting from changing the calibration objective. On unrelated heads test loss improved by 0.00769 yet both rankings worsened on average.

## PT007 | Decision rule tested on fresh seeds

After seeing PT006, split the 2,048 calibration rows per task into two halves of whole blocks. Fit both methods on one half and compare them on the other. Swap halves and average the two differences for each metric. Use partial sharing only when both means are strictly positive. Refit both options on all calibration rows and use the selected one. The test data never enter selection. Half-sample decisions need not transfer to the refit.

Seeds 74001–74048 were disjoint from PT006. Each condition used 2,048 training rows per task. Differences are relative to PT005. Brackets are pointwise 95% paired t intervals over seeds, with no adjustment for multiple comparisons.

| Condition | Accepted | Δ AP | Δ correlation |
|---|---:|---:|---:|
| Mixed | 31/48 | +0.00104 [0.00044, 0.00163] | +0.00206 [0.00121, 0.00291] |
| Shared | 13/48 | −0.000041 [−0.000091, 0.000008] | −0.000025 [−0.000082, 0.000032] |
| Unrelated heads | 1/48 | −0.000012 [−0.000035, 0.000012] | −0.000014 [−0.000041, 0.000014] |
| Conflicting objectives | 0/48 | 0 observed | 0 observed |

Among the 31 mixed acceptances, both metrics improved in 21, both fell in one, and nine had a tradeoff. The minimum correlation across the five tasks gained 0.00335 [0.00181, 0.00489]. The minimum AP gained 0.00054 [−0.00087, 0.00195], an inconclusive difference. Each minimum is computed separately by method, so the identity of the weakest task may change.

On the same fresh seeds, always using partial sharing gained 0.00177 AP and 0.00260 correlation on mixed tasks but lost 0.04346 correlation on conflicting tasks. The guard relinquishes some gains where partial sharing helps. Zero changes in the conflict sample mean all decisions fell back to baseline. They do not establish zero population risk.

## Scope and reproduction

The generator intentionally includes related tasks. Even unrelated heads share a latent basis. All results describe synthetic data and one fixed architecture. There is no external leaderboard estimate. The next useful check is to vary independently how much the hidden representations overlap, keeping the head relation and calibration budget fixed.

Run in this directory with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0 (versions used here on Linux CPU). The Mac runner remains unchanged. Reduce the worker count if needed. Run in a copy to keep the recorded TSVs intact.

```sh
python3 soft_share.py --jobs 5
python3 analyse_soft.py
python3 test_soft.py
python3 guard_share.py --jobs 5
python3 analyse_guard.py
```

Raw records are pt006.tsv and pt007.tsv. Their summary files contain all contrasts. A seed is the replication unit within a condition. Task scores, calibration subsets and repeated sample sizes are dependent. PT006 ops_to_best covers the shared trainer's matrix multiplies through its best checkpoint and excludes calibration. The follow-ups used 432 training fits in total. Baseline parity was checked against the original evaluator in all four conditions on seed 73001.
