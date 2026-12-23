# Separating decision coordinates from prediction coordinates

For a single raw contrast xⱼ let Vⱼ be its residual after projection on
every other column. Unlike the ordered innovation, this quantity does not
depend on which other candidates came first. The dual identity in
[ALGEBRA](ALGEBRA.md) gives

    Vⱼ = Dⱼ / ||Dⱼ||²           D = QTᵀ
    VⱼᵀY / ||Vⱼ|| = Bⱼ / ||Dⱼ||
    B = TC                       ||Dⱼ||² = (TTᵀ)ⱼⱼ.

This makes the entire matrix of conditional evidence one multiplication
and row normalisation. No explicit deletion loop, dense inverse, branch
labels, or stored tensor of residuals is needed. With fixed X, the squared
row norm is exactly the reduction in training SSE from adding that
feature last. Conditional evidence can be weak for both exact substitutes.
No transformation can establish their identities in that case.

For p outputs and q detail columns let zⱼ denote this standardised row,
r=16/17, and v the pooled full fit residual variance. The working gate is

    gⱼ = r sigmoid(½ [ r ||zⱼ||²/v − p log(17) ] − log(q)).

For a single residualised direction this is Gaussian conditional model
averaging with prior odds 1/q and a slab/noise variance ratio 16 in
normalised coordinates. Plug-in noise and simultaneous decisions are
approximations. This does not calibrate a joint posterior or FDR.

In dual, multiply detail rows of B by g and refit shared roots. In
dual_joint minimise ||Y−XW||² plus Σⱼ λⱼ ||Wⱼ||² with zero root penalties
and λⱼ=(1−gⱼ)/(gⱼ ||Dⱼ||²). This matches the desired partial shrinkage
when updating one coefficient with rivals profiled and unpenalised.
Simultaneous ridge is a coupled approximation. Compute it by the same
triangular matrix recurrence on an augmented bank, then store C'=QᵀXW
in the original orthogonal basis. Thus the held-out mapping is X*TC'.
In exact arithmetic the fitted map is invariant to all permutations
that preserve the supplied set, even though the individual orthogonal
coordinates differ. Both alternatives use the same gate as the ordered
method. Their tests include order invariance and a gradient check.

The full prediction is order independent in these two arms. A zero raw
coefficient removes its own contrast only. To merge an entire subtree,
suppress its descendants as well. The predictive *effect* of a contrast
can appear in other coordinates after changing basis. The decomposition
must not be interpreted as unique causal attribution.
