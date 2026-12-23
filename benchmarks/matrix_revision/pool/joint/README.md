# Can contexts help discover private directions?

This synthetic experiment joins the previous matrix pooling and hidden direction tests. The yeast benchmark has one measured output and provides no natural panel of independently labelled contexts, so it is not reused as artificial multi-task evidence.

## Design

Twelve tasks share a coordinate system of dimension 32. Groups of four share three hidden orthogonal quadratic directions with strengths 0.65, −0.42 and 0.22. Each has a unique orthogonal effect 0.30. Fresh Gaussian observations have unit noise plus a nuisance 120 tanh(r + 0.03z). Training estimates nuisance coefficients from a supplied intercept, tanh(r) and z times its derivative. The amplitude ratio is relative to noise. This is not blind nuisance discovery. Use 384 training, 192 calibration and 512 test observations per task. Small uses 192 training. Aligned uses identical design rows across tasks and 60% shared noise variance. Perm applies one common row permutation to the aligned non-nuisance responses across training and calibration and evaluates against the nuisance alone. Flip reverses one strong sign in every third task. Unrelated has no shared group.

## Fit

For centered residuals define K = Xᵀ diag(r) X / n and B(K) = K[I − (I − K²/(tr(K²)+ε))^16]. Four squarings implement the power. Predict with centered quadratic form xᵀMx − tr M. Each step fits a scalar along the proposed matrix by training least squares. Four steps form a revision. Flatten normalized B(K) into task rows S. W is off-diagonal softmax of 12 SSᵀ. No group IDs enter fitting.

- Local revises each task independently. Stack combines the local fit and W times the independently fitted matrices. Peer keeps only the second.
- Joint replaces K with WK before each bounded update, then fits another local revision on the remaining residual. Pooled omits local revision. Shuffle permutes the attention graph.
- Subtract fits a peer average of independent revisions to the training responses before local residual discovery. Sharp uses a fifth power for that residual. Fifth uses it alone. Inclusive gives the local task one vote alongside the effective peer count.
- Each fit calibrates up to two coefficients on independent rows via the smooth scalar Schur complement of the regularized two-channel Gram matrix. No eigendecomposition or inverse in the learner. check.py verifies calibration against direct normal equations and repeats one seed.

## Results

On 16 fresh paired seeds, shared-case joint minus local MSE −0.272 (descriptive paired 95% t interval −0.283 to −0.261), but joint minus stack +0.056 (+0.046 to +0.067). No evidence of a special advantage for joint discovery. Local, stack and joint matched 2.58, 2.96 and 2.82 signed axes out of four by one-to-one matching the largest absolute eigenvalues with squared cosine above 0.5. Weak and private recovery measure squared error below half true squared amplitude along known directions, not axis identification. False power is twice the squared Frobenius norm outside the span of true projectors, including angle errors. On permutations all quadratic power is false. Timings are per 12 tasks in ms, exclude scoring and are noisy.

Stack lowered false power from 0.372 to 0.297 in the shared case but increased it from 0.0152 to 0.0285 on permutation. Permuted attention still placed 98.9% of its mass on related peers. Preserved cross-task correlation can recover the group without recovering predictive features. Aligned rows reduced stack's MSE advantage from 0.328 to 0.027. Unrelated tasks showed no benefit. See paired.tsv for uncertainty. Secondary comparisons are exploratory.

## Where did the private response go?

Post hoc audit.py uses truth for scoring only. For Gaussian x, the covariance of centered quadratic forms A and B is 2 tr(AB) by the fourth-moment identity. Thus projecting the true coefficient matrix onto the two fitted proposals in Frobenius space gives the population-optimal prediction in that span. The nuisance depends on independent variables. This oracle optimizes total MSE, not private fidelity.

For stack, the mean projection of a unit private projector onto the proposal span has squared norm 0.063 vs 0.047 locally. After combining proposals the retained one-dimensional span has only 0.012. Even population-optimal stacking gives mean private amplitude 0.072 vs calibrated 0.073 (truth 0.30), with recovery 21% vs 27%. Joint gives 0.084 vs 0.085. More accurate calibration alone cannot repair this attenuation under the same objective. Private directions are poorly represented even before calibration. A useful next test would preserve multiple independent directions within each proposal and estimate their contributions separately. This does not prove a fundamental tradeoff.

## Reproduction

From this directory with NumPy, pandas and SciPy run

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec 'python joint.py fresh && python check.py && python audit.py' > joint.log 2>&1 &

Pilot at 77f8017 predates the additional ablations. Raw tables store per-seed means across tasks. Seeds, rather than correlated tasks, are the replication units.
