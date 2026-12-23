# Learning paths as matrices

20 December 2026. After the fixed directional test, try learning a sparse
matrix of connections instead of moving each feature to one new location.
The old two-centre test showed that a prevented crossing can coexist with
large errors in the weak contribution. The directional method also failed
when the two true features moved together across a boundary.

## New experiment

Use a fixed grid of possible local detectors. Each parent may use several
detectors. Multiple parents can use the same detector. Estimate nonnegative
connection weights by a recurrent matrix product with lateral competition,
local connectivity and elementwise thresholding. No explicit split or
merge instruction. Compare global connectivity, a single pass with no
competition and a fit restricted to the starting features. Preserve the
original model source. Use only matrix products, reductions and pointwise
operations in the recurrent update.

Give all methods the same context profiles. Use a 12 to 1 amplitude ratio
and overlapping unit-width Gaussian responses. Test an unresolved weak
shoulder, displacement, two distinct children of one feature, a shared
detector, equal profiles, a wrong profile, an absent weak component and a
row permutation. The clean test targets and generating weights never
enter the fit. Inspect total and weak-component error separately. Check
which responses carry the mass, since prediction alone cannot identify
a split. Fit using independent training rows, retain seeds 961–990 and
keep development seeds separate. This is a small matrix example with
known signatures. It does not establish discovery from arbitrary inputs.

## Follow-up after seeds 961–990

The identical-profile control has good prediction but a large allocation
error. No data-dependent decomposition is unique for identical signatures
on shared rows. Test a prior on wiring cost using fresh seeds 1001–1030.
Compare constant cost, cost increasing with distance to the starting
feature and a cost relative to the neighbourhood's average movement.
Calculate movement with one preliminary local pass, pooling offsets
weighted by mass over the two neighbours. All three use identical link
support. Add a shared shift of +0.6 with equal output profiles, and a
negative example where the weak component alone moves towards the strong
one. The latter opposes the prior. Evaluate ordinary split/merge and
permutation too. The additional preliminary fit costs extra. Treat the
result as a choice of prior, never as identification from equal profiles.
