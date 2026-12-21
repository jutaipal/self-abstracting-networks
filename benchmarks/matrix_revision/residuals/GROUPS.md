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
