# A residual for every possible merge

Let J be any set of raw contrasts one wants to merge away. It need
not be contiguous or belong to a single level. To reduce an entire
branch to its parent include that branch's split contrast and all finer
ones. To condition only on an arbitrary raw ancestor set, take J to be
the complement of that set. These choices are structural. The operator
does not infer which abstractions the user had in mind.

In the m-dimensional space of the original fit, construct

    Uⱼ = orth(T[J,:]ᵀ)                Lⱼ = Uⱼᵀ C
    Rⱼ = E + Q Uⱼ Lⱼ                ΔSSEⱼ = ||Lⱼ||²_F.

The same triangular matrix recurrence orthogonalises each small block.
Since Xᵀ Q Tᵀ=I, Q Uⱼ is an orthonormal basis of the part of span(X)
orthogonal to every retained raw column. Its dimension is |J| by full
rank. Thus Rⱼ is exactly the residual after all retained features refit,
and the increase in squared error follows by orthogonality to E.
A probe fⱼ needs only fⱼᵀ E + (fⱼᵀ Q) Uⱼ Lⱼ. The [batched implementation](groups.py)
stores no three-dimensional array indexed by training rows. Computation
of each loss increment uses only T and C. Raw-column permutations leave
the loss and residual invariant. Alternative merges may overlap, so their
losses should not be added together.

This also defines a smooth reversible gate for **one** proposed merge
with retention s between zero and one. Store C(s)=C−(1−s)UⱼLⱼ
and keep the original C in memory for revision. At s=0 the subtree
is completely merged and at s=1 it is restored. For every intermediate
s the displacement is orthogonal to the reduced fit and the training
SSE increases by exactly (1−s)² ||Lⱼ||². No inversion of a vanishing
gate is required. The change is smooth in features and s on the
full-rank domain. Multiple overlapping soft changes generally do not
commute. For nested raw deletion sets, the removed subspaces are nested
and their projectors do commute. Successive differences are mutually
orthogonal projectors, giving an exact multilevel decomposition.

## Simultaneous overlapping merges

Sequentially applying two gates whose subspaces overlap can make the
result depend on the order. Instead solve one quadratic problem entirely
in the m by p coefficient space. Let λⱼ=exp(aⱼ) be a smooth merge pressure
for each proposed group.

    minimise ||Z−C||²_F + Σⱼ λⱼ ||UⱼᵀZ||²_F
    (I + Σⱼ λⱼ UⱼUⱼᵀ) Z = C

The matrix is positive definite and has all eigenvalues at least one.
The update is therefore unique, permutation independent in the group
list and nonexpansive in C with fixed pressures and subspaces. For one
group, Z=C−[λ/(1+λ)]U Uᵀ C. This is precisely the reversible gate above
with retention sigmoid(−a). For strong joint pressure the limit is the
orthogonal projection onto the common complement of all removed
subspaces. Restore C before recalculating new pressures so that a
feature can reappear. Repeating the shrinkage on its own output would
eventually erase evidence. Overlapping requests both penalise shared
directions, even when the requests coincide.

The implementation stacks I and exp(aⱼ/2) Uⱼᵀ vertically and applies
the same matrix-product recurrence, with targets C above zero rows.
The tested batch uses equal-size sets. Different widths can share the
same identity block by stacking their rows. An exact dense solve appears
only as a test reference. Validated properties include reversed submission
order, agreement with the single-merge formula, gradients and contraction.
No predictive benefit is claimed for this extension yet.
