# Efficiency and few-shot transfer: falsifiable claims for self-abstraction

17 Dec 2026. Response to the constructive critique that human abstraction
does not imply greater accuracy from a fixed dataset. This note separates
representation, executed computation, and transfer. It provides exact
conditional linear-model theorems, not a proof of universal superiority
or a model of human cognition.

## 1. Four separate predictions

Compare self-abstraction to the SAME recursive discovery, residual
fitting, data splits, proposal budget, and final capacity with the
abstraction/revision operation disabled. Also compare optimized
conventional joint factorization, pretrained representations, pruning,
distillation and low-rank compression, as applicable. Match the relevant
budget, not merely the number of neurons. Predeclare metrics and
conditions before evaluating fresh seeds:

1. IID: held-out prediction and per-mechanism interventions at matched
   data and training/inference budgets.
2. OOD/composition: unseen combinations of known primitives, and separate
   genuinely novel/private rules, without leaking target evidence.
3. Transfer: target observations needed to attain a specified error;
   charge source pretraining, storage and any target adaptation separately.
4. Execution: actual arithmetic, peak/retained memory and measured latency
   at a specified error; implement shared/sparse computation rather than
   counting zero weights in a dense kernel.

A predeclared experiment that finds no benefit on any endpoint challenges
the claim in that regime. It cannot logically falsify all possible
architectures or all possible data distributions. If standard low-rank
or multitask models match the result, that supports reusable structure,
not a distinctive advantage of self-abstraction. The hypothesis needs
an additional comparison showing that learning and revising that structure
improves on strong conventional constructive methods. Human behavior is
motivation, not evidence of any of these inequalities.

## 2. Exact executed computation theorem

Let x in R^d and J scalar task responses be y=B^T x with B a d by J
matrix. Suppose B=UA, with U d by r, A r by J, and r<=min(d,J).
The dense execution uses dJ multiply-accumulate operations (MACs,
counting initialization from zero). Shared execution first computes
h=U^T x, then y=A^T h; it uses dr+rJ MACs. Both compute exactly the
same outputs in real arithmetic. With stored dense arrays, parameter
counts are likewise dJ and r(d+J), excluding metadata and activations.

Thus sharing strictly reduces this execution count iff

    r(d+J)<dJ, or r<dJ/(d+J).

For fixed d,r and repeated evaluation of all J outputs, the dense/shared
MAC ratio is dJ/[r(d+J)], tending to d/r as J grows. The gain depends
on reusing h for the SAME input. With a single requested output, a
precomputed dense coefficient vector costs d MACs, whereas explicit
factor execution costs dr+r; for r>=1 there is no arithmetic advantage
by this comparison. Caching a precomputed h across task requests or
having multiple outputs per input changes the accounting. If B is
sparse and truly executed sparsely, compare to nnz(B) MACs, not dJ.
Memory traffic, launch overhead, vectorization and latency do not
follow solely from these counts. Training cost is not covered.

For an orthonormal learned U, take A=U^T B. With E[xx^T]=I, the total
excess prediction loss over all outputs is exactly

    E ||B^T x - A^T U^T x||² = ||(I-UU^T)B||_F².

This identity quantifies the cost of approximation, rather than
assuming every abstraction preserves prediction. Best rank-r
approximation is the ordinary truncated SVD with tail singular-value
energy; no method can beat that optimum on this criterion for fixed B.
If an exact shared representation exists, the two execution costs can
be compared at identical function values. A private residual matrix
D can be added: B=UA+D. If D is executed with a true sparse kernel,
the MAC count is r(d+J)+nnz(D), plus any separately counted combination
overhead. Retain a residual only when its predictive value justifies
the added storage and execution. This is a precise efficiency target,
not a reason to discard a real private mechanism.

## 3. Exact few-shot transfer theorem with a learned abstraction

Assume the target task is y=x^T beta+epsilon with x~N(0,I_d),
epsilon~N(0,sigma²), independent, and n independent target examples.
A rank-r orthonormal U has been learned from independent source
observations. Condition on U and beta. Define

    q=||(I-UU^T)beta||².

Fit only the r target coefficients by ordinary least squares on U^T x.
Gaussian orthogonality implies the discarded component of x is
independent of U^T x. It acts as independent mean-zero noise of
variance q. The conditional population excess MSE (averaging target
training noise and design, excluding irreducible test label noise) is,
for n>r+1,

    R_transfer(n) = q + (sigma²+q)*r/(n-r-1).

Proof: target design Z has n rows of iid N(0,I_r). Conditional on Z,
the coefficient error covariance is (sigma²+q)(Z^T Z)^(-1).
A standard inverse-Wishart expectation gives E[(Z^T Z)^(-1)]
=I_r/(n-r-1). Orthogonality makes test error the sum of q and the
squared coefficient error. The Wishart identity is an established
result and is not independently Lean-proved here.

Full d-coordinate OLS on the same target data, for n>d+1, has

    R_full(n)=sigma²*d/(n-d-1).

By multiplying positive denominators and cancelling n-1,

    R_transfer(n)<R_full(n)
    iff q < sigma²*(d-r)/(n-d-1).

Thus exact abstraction q=0, r<d, strictly improves expected prediction
at the same finite n. Imperfect abstraction trades bias against variance:
it may help at small n but lose at sufficiently large n. If r+1<n<=d+1,
the full-OLS expected-risk formula does not apply; regularized baselines
remain essential. This is not a lower bound on full ridge, Bayesian
multitask learning or pretrained neural models.

To attain a target expected excess error epsilon>q, a sufficient and
necessary real-valued lower bound on n in the OLS risk formula is

    n >= r+1 + r*(sigma²+q)/(epsilon-q),

subject to n>r+1 and rounding to an integer. Full OLS replaces r by d
and q by 0. Exact shared structure gives required sample counts of
order r versus d at fixed noise/error ratio. Source sample cost is not
free; the result is conditional transfer with independently learned U.
For many target tasks the upfront source-learning cost may be
amortised. If q>=epsilon and sigma²+q>0, increasing n cannot attain that
target error with this fixed subspace. This is why private residuals
and revisions are necessary rather than simply stronger compression.

If epsilon=0 or sigma=0 handle degenerate noiseless cases separately.
The formula measures expected error; it is not a high-probability
sample guarantee or a bound on every realization. No assumed
relationship between biological mechanism rank and computational
rank beyond the explicit linear model.

## 4. A stronger same-information comparison

An arbitrary fixed dataset contains the same information for every
learner. Low-rank structure is a prior/inductive bias learned on
source tasks. With the same source information a joint Bayesian
method or conventional transfer learner can exploit it. The theorem
therefore does not establish that a fixed-capacity CNN cannot transfer.
It establishes that reusable structure can lower the effective number
of target coefficients and executed arithmetic under specified
conditions, and identifies a precise failure condition.

A matched ablation can keep source discovery, fitted coefficients,
target learner and rank identical but replace a shared reconstruction
of a feature bank with its unmodified source anchors. Compare this
against the best joint rank-r fit (SVD in the linear case), and against
a source-covariance prior with full target shrinkage. A gap to the
frozen-anchor ablation measures that reconstruction operation in
this pipeline, not all possible recursive features-first algorithms.
If reconstruction equals SVD, identical results are required, not
counted as a new algorithmic advantage.

Next: a controlled raw-Gaussian-design target transfer benchmark with
shared, partly private and new private tasks, measured over target
sample counts; actual dense vs factor execution with identical
predictions. Then use the same comparison on motif/context data:
hold out TF combinations and quantify target samples, rare-feature
intervention accuracy, and actual sparse/factor execution. In the
neural setting train and adaptation budgets must also be matched.
The algebraic Lean certificates address the inequalities and cost
identity, not the Gaussian integral or inverse-Wishart proof.
