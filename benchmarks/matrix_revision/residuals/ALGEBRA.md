# Orthogonal innovations with reversible detail

Let X be the centred n by m bank of candidate responses and Y the
centred n by p targets. Order columns with general responses before
their refinements. The order can include any number of abstraction levels.
It is a structural prior. Orthogonality alone cannot identify generality.

## Soft splitting

For a column h and context logits ZW, set d=h ⊙ tanh(ZW).
The two children are (h+d)/2 and (h−d)/2. They sum to h, and the
difference is d. It suffices to keep the parent and one contrast, so
the representation avoids the exact redundancy of storing all three.
Apply this simultaneously at each level. The transformation between leaves
and the parent-plus-contrasts bank is invertible on the complete tree.

## Three shared matrices

Initialise T to a diagonal matrix normalising each column of X and Q=XT.
Let U be the fixed strict upper-triangle mask. Recurrently compute

    A = I − U ⊙ (QᵀQ)
    D = diag(column norms of QA)⁻¹
    Q ← Q A D                  T ← T A D

D uses elementwise reciprocal square roots. In exact arithmetic m−1
rounds suffice on a full column rank bank. Initially the first column
has unit norm. If the first j are orthonormal they are unchanged. The
new column j+1 subtracts its orthogonal projection on that entire prefix
and is normalised. It is nonzero because every update is invertible upper
triangular before normalisation and the input has full rank. Induction
also proves that the first j columns always span the original prefix.
Thus this is an ordered parallel version of Gram–Schmidt. No linear
solve, eigendecomposition or learned feature identity is needed.

    C = QᵀY                    E = Y − Q C
    P = Q diag(g) C            P* = X* T diag(g) C

Q contains orthogonal innovations, T transports the same change of
basis to unseen rows and C contains the response coefficients. E is
the full-bank unexplained residual. At an arbitrary cut r, Q[:,:r] C[:r]
is the exact training least-squares fit of that prefix. Its orthogonal
residual comprises all finer innovations and E. The rank-one contributions
qⱼ Cⱼ are mutually orthogonal in Frobenius inner product, even after
individual scalar gating. This describes training geometry only.
Never re-orthogonalise on the test set.

## One residual per feature, without n × m × p storage

A fixed or soft incidence matrix S of shape m by b describes which
innovation channels explain each query. Its columns can encode all
earlier levels, strict ancestors, competing branches or single omissions.

    Rⱼ = Y − Q diag(S[:,j]) C
    scores = Fᵀ E + ((Fᵀ Q) ⊙ (1−Sᵀ)) C

For n by b probes F, row j of scores is exactly F[:,j]ᵀ Rⱼ. Expand
Y=E+QC to prove it. Strict ancestor masks refer to *orthogonal channels*.
A non-prefix subset of raw columns generally spans a different subspace.
Binary masks are orthogonal projections. Soft masks continuously scale
the influence of each channel without guaranteeing idempotence.

For a different question, removing one raw column and refitting every
other column at any depth, define

    D = Q Tᵀ                 B = T C
    R⁻ʲ = E + D[:,j] B[j,:] / ||D[:,j]||².

Indeed XᵀD=I, hence D[:,j] is orthogonal to all rivals and belongs to
span(X). The removed component is the projection of Y on this direction.
All residuals therefore use just E, D and a row-scaled B. Their query
scores for one probe per column reduce to FᵀE plus the row-scaled B
multiplied by diag(FᵀD). Raw private directions need not be orthogonal
to each other. Distinguish the dual basis from orthogonal innovations.

## Merging, feedback and limits

Set gates on a refinement subtree to zero for an effective merge and
restore them to recover its full contribution. In the actual network
continuous gates approach these endpoints. Evidence C is always computed
*before* gating, so inactive intermediate levels cannot starve a deep
innovation. Merging suppression does not reclaim memory. The first
experiment uses smooth Gaussian shrinkage on unit columns with a
slab/noise variance ratio of 16, prior odds 1 per number of detail
channels and a pooled residual variance estimate. Supplied roots
remain unpenalised. This is a replaceable predictive rule.

Exact hard changes to the rank of a continuous orthogonal projector
are impossible along a connected path. Its trace would be a continuous
integer. Keep the coordinates alive, change their contribution smoothly.
For degeneracy append √λ I to X and zeros to Y with λ>0. This is smooth
even at duplicates. Orthogonality then holds in the lifted space, with
QdataᵀQdata = I − λ TᵀT on the observed rows. The training complement E
is orthogonal to every channel in the relevant space. Retaining a
fraction g of a channel and withholding 1−g does not make those two
fractions orthogonal to each other.

Each dense round costs O(nm²+m³). The finite-depth proof is a reference
construction, not a speed claim. Finite precision, ordering among peers
and excessive dictionary width require separate checks.
