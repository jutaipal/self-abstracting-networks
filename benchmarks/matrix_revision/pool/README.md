# Predictive pooling with local revision

Synthetic multi-output experiment. Unknown related contexts can lend evidence to each other. One unit intervention in column j has effect B_ij in context i. The 512 input coordinates are supplied, not discovered. Four strong effects identify each hidden group of four contexts. Three weak effects are shared and one effect per context is private. The unrelated control gives each context distinct effects. There are 16 contexts, 192 training observations each by default and 384 fresh test observations each. A nonlinear nuisance of amplitude 120 relative to unit noise is approximated with a supplied three-column tangent basis. This is an easier nuisance task than discovering that basis. No test labels enter training.

## Matrix rule

Fit the nuisance by orthogonal projection and denote remaining training labels by Y. Rows of B correspond to contexts. Compute initial normalized scores X_i^T Y_i / ||Y_i||, smoothly shrink small scores, normalize each row of this signature S, then form off-diagonal W = softmax(10 S S^T) with a fixed diagonal mask. Group IDs are used only to score attention and in the oracle diagnostic. W stays fixed over four updates. For q_i = sum_j W_ij², let A_i = (W_i + q_i e_i)/(1+q_i). This self weight minimizes the variance of a mixture of the local estimate and an independent equal-variance peer average. Indeed the relative variance is h² + (1-h)² q_i for self weight h.

At each update, using batched products, compute

    R_i = Y_i - X_i B_i^T
    D_i = B_i + R_i^T X_i / n
    M = A D
    H = A (D ⊙ D) - M ⊙ M
    U = M ⊙ sigmoid((M² - H)/(2 V) - c)
    B = U + (D - U) ⊙ sigmoid((D - U)²/(2 v) - c)

Squares in gates are elementwise. H is weighted variance. With equal weights on k contexts and one isolated value b, M² - H = (2-k)b²/k². For k > 2 the isolated value cannot generate positive shared evidence by increasing its magnitude. Equal effects b instead yield b². Private corrections remain possible in either case. This is reversible soft pooling of coefficients, not an invertible transform or literal neuron creation. All fitted operations are smooth with numerical floors. No matrix inversion, discrete feature selection or backpropagation library is required.

For independent designs v_i = ||R_i||²/n² and V = (A ⊙ A)v. For identical designs V_i = ||(A R)_i||²/n². To see why, consider a fresh independent null column x with identity covariance. Conditional on fixed residuals and weights the pooled score is x^T (A R)_i / n. Its variance includes every cross term. Four equally weighted replicates with pairwise correlation 0.6 have variance 0.7v rather than 0.25v. Adaptive reuse of training data breaks exact calibration. Neither gate is a p-value. The half-odds test uses c = 6 + log(2) instead of 6 because both paths can admit a feature. This is a prior choice and not a multiple testing guarantee.

## Reading the outputs

MSE is against noiseless independent targets including the nuisance. Weak, strong and private are proportions with squared coefficient error below half of the true squared effect. False is the mean per-context sum of squared null effects, equal to expected null prediction power under the independent Gaussian coordinates. Coef is total coefficient error per context. Mass is attention to same-group peers. Milliseconds include fit time, exclude data generation and scoring, and are approximate. Split methods reserve half the training rows for attention, then estimate coefficients on the other half. Controls permute only the non-nuisance training labels and score against the nuisance alone. The aligned permutation uses one row permutation across contexts. Intervals use paired seed differences, not features as independent units.

Run from this directory with Python, NumPy, pandas and SciPy. Use a clean checkout for a new experiment because checkpoints are reused by filename.

    export OPENBLAS_NUM_THREADS=1
    nohup bash -ec 'python confirm.py && python analyse.py && python aligned.py && python budget.py' > reproduction.log 2>&1 &

For the small latest panel alone use budget.py. Raw results are confirm.tsv, aligned.tsv and budget.tsv. The initial pilot is archived at 915c7ad, revised pilot at 5fe09e2. The dense diagnostic is a finite Richardson iteration without a convergence guarantee. The split correction and original comparator differ both in inclusion of the self observation and the scatter penalty. The experiment does not isolate those contributions.

## Findings

- In confirm.tsv (32 seeds), agree vs local at n=192 reduced clean MSE by 0.0882 (paired 95% interval for reduction 0.0818–0.0946). Weak recovery rose from 18.7% to 81.0%. False power difference +0.00040 (−0.00214 to +0.00295). Shuffled attention gave 0.244 MSE, removing private correction reduced private recovery to 1.6%. Learning attention on disjoint rows retained an advantage over the equal-data split_local (0.340 vs 0.714), losing to full-data local. At 96/192/384 observations agree recovered 16/81/99.8% weak effects. Unrelated tasks showed no material MSE benefit.
- The aligned experiment falsified the independence assumption. On shared input rows with 60% common noise the original gate reached 29.92 MSE, covariance correction 0.150, local 0.183. Joint permutation left 0.0587 false power versus local 0.0499. Attention still grouped contexts even after permutation, since joint label dependence survives. Grouping is insufficient evidence of a predictive feature.
- Fresh 32-seed budget panel. For common noise, agree_half vs local reduced MSE from 0.1933 to 0.1552 and raised weak recovery from 17.8% to 26.7%. Private recovery 96.3%, fit time 7.6 vs 4.4 ms. Joint permutation false power 0.0318 vs 0.0445, but local_half did better at 0.0214. The MSE gain vs local_half was 0.0347 (0.0271–0.0424). Unrelated task weak recovery fell from 17.1% to 12.9% vs original local. No universal dominance.
- This measures mechanism retention given known coordinates and known row alignment. Learning latent coordinates, correlated proxy rejection, comparisons to tuned multi-task baselines and stability over longer iterations remain open.
